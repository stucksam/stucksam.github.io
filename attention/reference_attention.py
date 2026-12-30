"""Small, runnable reference implementations for the attention article.

These are deliberately clear rather than fused or production-optimised. They
operate on a whole causal sequence. The KDA recurrence also returns state for
continuation. See test_kimi_attention.py for numerical and gradient checks.

KDA: https://arxiv.org/abs/2510.26692
MoBA: https://arxiv.org/abs/2502.13189
"""

import torch
from dataclasses import dataclass
from torch import Tensor, nn
from torch.nn import functional as F


def kda_step(state: Tensor, q: Tensor, k: Tensor, v: Tensor,
             alpha: Tensor, beta: Tensor, scale: float = 1.0) -> tuple[Tensor, Tensor]:
    """One KDA update, using the paper's [key, value] state orientation.

    Leading dimensions (for example batch and heads) must match. q, k, alpha
    end in d_key, v ends in d_value, beta has only the leading dimensions.
    Inputs q and k are already L2-normalized. alpha is retention, not log decay.
    scale=1 follows the written recurrence; kernels often scale q by d_key**-.5.
    """
    decayed = alpha.unsqueeze(-1) * state
    prediction = torch.einsum("...kv,...k->...v", decayed, k)
    error = v - prediction
    state = decayed + beta[..., None, None] * k[..., :, None] * error[..., None, :]
    output = torch.einsum("...kv,...k->...v", state, q) * scale
    return output, state


def kda_recurrent(q: Tensor, k: Tensor, v: Tensor, alpha: Tensor, beta: Tensor,
                  initial_state: Tensor | None = None,
                  scale: float = 1.0) -> tuple[Tensor, Tensor]:
    """Causal recurrence over [B,T,H,d] tensors, returning output and final state.

    beta is [B,T,H], alpha is [B,T,H,d_key]. State is [B,H,d_key,d_value].
    FP16/BF16 inputs accumulate in FP32. This token loop is a correctness
    reference, not the chunkwise parallel algorithm used for GPU training.
    """
    if q.ndim != 4 or q.size(1) == 0:
        raise ValueError("q must have shape [B,T,H,d_key] with T > 0")
    if k.shape != q.shape or alpha.shape != q.shape or beta.shape != q.shape[:-1]:
        raise ValueError("k/alpha must match q, beta must have shape [B,T,H]")
    if v.shape[:3] != q.shape[:3]:
        raise ValueError("v must share q's batch, time and head dimensions")
    dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    state_shape = (q.size(0), q.size(2), q.size(3), v.size(3))
    state = q.new_zeros(state_shape, dtype=dtype) if initial_state is None else initial_state.to(dtype)
    if state.shape != state_shape:
        raise ValueError("initial_state must have shape [B,H,d_key,d_value]")
    qf, kf, vf, af, bf = (x.to(dtype) for x in (q, k, v, alpha, beta))
    outputs = []
    for t in range(q.size(1)):
        output, state = kda_step(state, qf[:, t], kf[:, t], vf[:, t],
                                 af[:, t], bf[:, t], scale)
        outputs.append(output)
    return torch.stack(outputs, dim=1).to(v.dtype), state


class KimiDeltaAttention(nn.Module):
    """Educational KDA layer with causal convolutions, gates and head RMSNorm.

    Implements original Kimi Linear's unbounded log-decay parameterization.
    This is not a checkpoint loader. forward processes a complete sequence.
    Streaming the whole layer also requires convolution history, whereas
    kda_recurrent alone can continue directly from its returned matrix state.
    """

    def __init__(self, dim: int, heads: int = 4, conv_size: int = 4):
        super().__init__()
        if dim % heads or conv_size < 1:
            raise ValueError("dim must divide into heads, conv_size must be positive")
        self.heads, self.width, self.conv_size = heads, dim // heads, conv_size
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.conv = nn.Conv1d(3 * dim, 3 * dim, conv_size, groups=3 * dim, bias=False)
        self.decay = nn.Sequential(nn.Linear(dim, self.width, bias=False),
                                   nn.Linear(self.width, dim, bias=False))
        self.log_rate = nn.Parameter(torch.zeros(heads))
        self.decay_bias = nn.Parameter(torch.zeros(heads, self.width))
        self.beta = nn.Linear(dim, heads, bias=False)
        self.gate = nn.Sequential(nn.Linear(dim, self.width, bias=False),
                                  nn.Linear(self.width, dim, bias=False))
        self.norm_weight = nn.Parameter(torch.ones(heads, self.width))
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, time, dim = x.shape
        projected = self.qkv(x).transpose(1, 2)
        local = F.silu(self.conv(F.pad(projected, (self.conv_size - 1, 0))))
        q, k, v = (t.reshape(batch, time, self.heads, self.width)
                   for t in local.transpose(1, 2).chunk(3, dim=-1))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        z = self.decay(x).reshape_as(q).float() + self.decay_bias.float()
        log_alpha = -self.log_rate.float().exp()[None, None, :, None] * F.softplus(z)
        alpha, beta = log_alpha.exp(), self.beta(x).sigmoid()
        y, _ = kda_recurrent(q, k, v, alpha, beta, scale=self.width ** -0.5)
        yf = y.float()
        y = (yf * torch.rsqrt(yf.square().mean(-1, keepdim=True) + 1e-6))
        y = (y * self.norm_weight).to(x.dtype).reshape(batch, time, dim)
        return self.out(y * self.gate(x).sigmoid())


def moba_attention(q: Tensor, k: Tensor, v: Tensor, block_size: int = 4,
                   top_k: int = 3) -> Tensor:
    """MoBA over [B,T,H,d] tensors. top_k INCLUDES the mandatory current block.

    Routes each query/head using mean original keys of complete earlier blocks,
    then gathers their original tokens plus the current block. One softmax
    normalizes the union. No learned router, padding, or external kernels.
    Loops over query blocks to avoid building a full T-by-T attention matrix.
    All sequences in the batch have the same valid length; packed sequences,
    dropout, positional encodings, KV-cache updates and GQA are out of scope.
    """
    if block_size < 1 or top_k < 1:
        raise ValueError("block_size and top_k must be positive")
    if q.ndim != 4 or q.size(1) == 0 or k.shape != q.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError("q/k must be [B,T,H,d_key], v must be [B,T,H,d_value], T > 0")
    batch, time, heads, width = q.shape
    qh, kh, vh = (x.transpose(1, 2) for x in (q, k, v))
    dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    # Only complete blocks can ever be historical candidates.
    complete = time // block_size
    means = kh[:, :, :complete * block_size].to(dtype).reshape(
        batch, heads, complete, block_size, width).mean(dim=-2)
    batch_index = torch.arange(batch, device=q.device)[:, None, None, None]
    head_index = torch.arange(heads, device=q.device)[None, :, None, None]
    offsets = torch.arange(block_size, device=q.device)
    outputs = []
    for start in range(0, time, block_size):
        end = min(start + block_size, time)
        query = qh[:, :, start:end].to(dtype)
        block = start // block_size
        keep = min(top_k - 1, block)
        local = torch.arange(start, end, device=q.device)
        indices = local.view(1, 1, 1, -1).expand(batch, heads, end - start, -1)
        if keep:
            # Future and current block summaries never enter this routing score.
            scores = query @ means[:, :, :block].transpose(-1, -2)
            selected = scores.topk(keep, dim=-1).indices
            historical = (selected[..., None] * block_size + offsets).flatten(-2)
            indices = torch.cat((historical, indices), dim=-1)
        selected_k = kh[batch_index, head_index, indices].to(dtype)
        selected_v = vh[batch_index, head_index, indices].to(dtype)
        logits = (query.unsqueeze(-2) * selected_k).sum(-1) * width ** -0.5
        positions = torch.arange(start, end, device=q.device)
        logits = logits.masked_fill(indices > positions[None, None, :, None], float("-inf"))
        y = (logits.softmax(-1).unsqueeze(-1) * selected_v).sum(-2)
        outputs.append(y)
    return torch.cat(outputs, dim=2).transpose(1, 2).to(v.dtype)


class MixtureOfBlockAttention(nn.Module):
    """Projected multi-head MoBA layer, without model-specific positional encoding."""

    def __init__(self, dim: int, heads: int = 4, block_size: int = 4, top_k: int = 3):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must divide into heads")
        self.heads, self.width = heads, dim // heads
        self.block_size, self.top_k = block_size, top_k
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, time, dim = x.shape
        q, k, v = (t.reshape(batch, time, self.heads, self.width)
                   for t in self.qkv(x).chunk(3, dim=-1))
        y = moba_attention(q, k, v, self.block_size, self.top_k)
        return self.out(y.reshape(batch, time, dim))


def causal_mask(scores: Tensor, key_positions: Tensor) -> Tensor:
    """Mask keys that occur after each query position."""
    query_positions = torch.arange(scores.size(1), device=scores.device)
    return scores.masked_fill(key_positions[None, None, :] > query_positions[None, :, None], float("-inf"))


def attend_selected(q: Tensor, k: Tensor, v: Tensor, indices: Tensor, valid: Tensor | None = None) -> Tensor:
    """Attention over per-query selected entries.

    q is [batch, time, heads, width], k and v are [batch, entries, width]
    and indices is [batch, time, selected].
    """
    batch, time, heads, width = q.shape
    selected = indices.size(-1)
    gather = indices[:, :, :, None].expand(batch, time, selected, width)
    selected_k = k[:, None].expand(-1, time, -1, -1).gather(2, gather)
    selected_v = v[:, None].expand(-1, time, -1, -1).gather(2, gather)
    logits = torch.einsum("bthd,btkd->bthk", q, selected_k) * width ** -0.5
    if valid is not None:
        logits = logits.masked_fill(~valid[:, :, None, :], float("-inf"))
    weights = logits.softmax(dim=-1)
    if valid is not None:
        weights = torch.where(valid.any(dim=-1)[:, :, None, None], weights, torch.zeros_like(weights))
    return torch.einsum("bthk,btkd->bthd", weights, selected_v)


class DeepSeekSparseAttention(nn.Module):
    """DSA-style token selection over a shared (MQA-like) KV cache."""

    def __init__(self, dim: int, heads: int = 4, index_heads: int = 2, top_k: int = 8):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.width, self.top_k = heads, dim // heads, top_k
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * self.width, bias=False)  # one KV set, shared by heads
        self.index_q = nn.Linear(dim, index_heads * self.width, bias=False)
        self.index_k = nn.Linear(dim, index_heads * self.width, bias=False)
        self.index_weight = nn.Parameter(torch.ones(index_heads))
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, time, dim = x.shape
        q = self.q(x).view(batch, time, self.heads, self.width)
        k, v = self.kv(x).chunk(2, dim=-1)
        iq = self.index_q(x).view(batch, time, -1, self.width)
        ik = self.index_k(x).view(batch, time, -1, self.width)
        # The inexpensive indexer ranks every earlier token before main attention.
        index_scores = torch.einsum("btjd,bsjd->btsj", iq, ik).relu()
        index_scores = (index_scores * self.index_weight).sum(dim=-1)
        positions = torch.arange(time, device=x.device)
        index_scores = index_scores.masked_fill(positions[None, None, :] > positions[None, :, None], float("-inf"))
        selected = index_scores.topk(min(self.top_k, time), dim=-1).indices
        valid = selected <= positions[None, :, None]
        y = attend_selected(q, k, v, selected, valid)
        return self.out(y.reshape(batch, time, dim))


class CompressedSparseAttention(nn.Module):
    """CSA-style learned block compression, sparse global read, and local window."""

    def __init__(self, dim: int, heads: int = 4, block_size: int = 4, top_k: int = 4, window: int = 8):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.width = heads, dim // heads
        self.block_size, self.top_k, self.window = block_size, top_k, window
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * self.width, bias=False)
        self.pool_logits = nn.Linear(dim, 1, bias=False)
        self.index_q = nn.Linear(dim, self.width, bias=False)
        self.index_k = nn.Linear(self.width, self.width, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def compress(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return one learned KV pair per complete-or-padded sequence block."""
        batch, time, _ = x.shape
        pad = (-time) % self.block_size
        if pad:
            x = torch.cat((x, torch.zeros(batch, pad, x.size(-1), device=x.device, dtype=x.dtype)), dim=1)
        blocks = x.view(batch, -1, self.block_size, x.size(-1))
        logits = self.pool_logits(blocks).squeeze(-1)
        weights = logits.softmax(dim=-1)
        k, v = self.kv(blocks).chunk(2, dim=-1)
        return (weights[..., None] * k).sum(dim=2), (weights[..., None] * v).sum(dim=2), logits

    def _global_indices(self, x: Tensor, compressed_k: Tensor) -> tuple[Tensor, Tensor]:
        batch, time, _ = x.shape
        score = torch.einsum("btd,brd->btr", self.index_q(x), self.index_k(compressed_k))
        # A global block is visible only once its final source token is in the past.
        block_ends = torch.arange(compressed_k.size(1), device=x.device) * self.block_size + self.block_size - 1
        positions = torch.arange(time, device=x.device)
        score = score.masked_fill(block_ends[None, None, :] > positions[None, :, None], float("-inf"))
        selected_scores, indices = score.topk(min(self.top_k, compressed_k.size(1)), dim=-1)
        # Early tokens may have no completed global block. Their global contribution is zero.
        return indices, selected_scores.isfinite()

    def forward(self, x: Tensor) -> Tensor:
        batch, time, dim = x.shape
        q = self.q(x).view(batch, time, self.heads, self.width)
        global_k, global_v, _ = self.compress(x)
        indices, valid = self._global_indices(x, global_k)
        global_y = attend_selected(q, global_k, global_v, indices, valid)

        # A direct local path retains token-level detail near the current token.
        local_k, local_v = self.kv(x).chunk(2, dim=-1)
        local_scores = torch.einsum("bthd,bsd->bths", q, local_k) * self.width ** -0.5
        positions = torch.arange(time, device=x.device)
        local_scores = local_scores.masked_fill(positions[None, None, None, :] > positions[None, :, None, None],
                                                float("-inf"))
        local_scores = local_scores.masked_fill(
            positions[None, None, None, :] < (positions - self.window + 1)[None, :, None, None], float("-inf"))
        local_y = torch.einsum("bths,bsd->bthd", local_scores.softmax(-1), local_v)
        return self.out((global_y + local_y).reshape(batch, time, dim))


class HeavilyCompressedAttention(CompressedSparseAttention):
    """HCA reads every heavily compressed block instead of selecting Top-K blocks."""

    def forward(self, x: Tensor) -> Tensor:
        batch, time, dim = x.shape
        q = self.q(x).view(batch, time, self.heads, self.width)
        k, v, _ = self.compress(x)
        scores = torch.einsum("bthd,brd->bthr", q, k) * self.width ** -0.5
        ends = torch.arange(k.size(1), device=x.device) * self.block_size + self.block_size - 1
        positions = torch.arange(time, device=x.device)
        scores = scores.masked_fill(ends[None, None, None, :] > positions[None, :, None, None], float("-inf"))
        valid = ends[None, None, :] <= positions[None, :, None]
        weights = scores.softmax(-1)
        weights = torch.where(valid[:, :, None, :].any(dim=-1, keepdim=True), weights, torch.zeros_like(weights))
        y = torch.einsum("bthr,brd->bthd", weights, v)
        return self.out(y.reshape(batch, time, dim))


class QwenSparseAttention(nn.Module):
    """QSA-style micro-block indexing followed by token-level sparse attention.

    The lightweight indexer is MQA-like: many query heads share one compressed
    key stream.  The core path below also shares KV for readability.  Production
    QSA additionally uses its model-specific RoPE and fused sparse kernels.
    """

    def __init__(self, dim: int, heads: int = 4, index_heads: int = 2,
                 block_size: int = 4, token_budget: int = 8):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.width = heads, dim // heads
        self.block_size, self.token_budget = block_size, token_budget
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * self.width, bias=False)
        self.index_q = nn.Linear(dim, index_heads * self.width, bias=False)
        self.index_k = nn.Linear(dim, self.width, bias=False)  # one shared index key head
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, time, dim = x.shape
        q = self.q(x).view(batch, time, self.heads, self.width)
        k, v = self.kv(x).chunk(2, dim=-1)
        index_q = self.index_q(x).view(batch, time, -1, self.width)
        index_k = self.index_k(x)

        # Average raw keys first.  RoPE would be applied after this step in QSA,
        # so a block does not average vectors with different rotary phases.
        pad = (-time) % self.block_size
        if pad:
            index_k = torch.cat((index_k, torch.zeros(batch, pad, self.width, device=x.device, dtype=x.dtype)), dim=1)
        block_k = index_k.view(batch, -1, self.block_size, self.width).mean(dim=2)
        block_k = nn.functional.rms_norm(block_k, (self.width,))
        index_q = nn.functional.rms_norm(index_q, (self.width,))

        scores = torch.einsum("btjd,bmd->btmj", index_q, block_k).relu().sum(dim=-1)
        positions = torch.arange(time, device=x.device)
        block_ends = torch.arange(block_k.size(1), device=x.device) * self.block_size + self.block_size - 1
        scores = scores.masked_fill(block_ends[None, None, :] > positions[None, :, None], float("-inf"))
        blocks_to_keep = min((self.token_budget + self.block_size - 1) // self.block_size, block_k.size(1))
        selected_scores, selected_blocks = scores.topk(blocks_to_keep, dim=-1)

        # Expand selected blocks back to their original token indices for core attention.
        offsets = torch.arange(self.block_size, device=x.device)
        block_tokens = (selected_blocks[..., None] * self.block_size + offsets).flatten(-2)
        block_valid = selected_scores.isfinite()[..., None].expand(-1, -1, -1, self.block_size).reshape(batch, time, -1)
        block_valid = block_valid & (block_tokens < time) & (block_tokens <= positions[None, :, None])

        # Always retain the current incomplete block for local precision.
        tail_start = (positions // self.block_size) * self.block_size
        tail_tokens = tail_start[:, None] + offsets[None, :]
        tail_tokens = tail_tokens[None].expand(batch, -1, -1)
        tail_valid = (tail_tokens < time) & (tail_tokens <= positions[None, :, None])
        # A completed current block may already be selected. Include it only once.
        tail_valid = tail_valid & ~((tail_tokens[..., None] == block_tokens[:, :, None, :])
                                    & block_valid[:, :, None, :]).any(dim=-1)
        indices = torch.cat((block_tokens, tail_tokens), dim=-1).clamp_max(time - 1)
        valid = torch.cat((block_valid, tail_valid), dim=-1)
        y = attend_selected(q, k, v, indices, valid)
        return self.out(y.reshape(batch, time, dim))


@dataclass
class CSA2State:
    keys: Tensor
    values: Tensor
    indices: Tensor
    valid: Tensor


class CSA2Layer(CompressedSparseAttention):
    """Reference for CSA2's Full, Reindex, and Reuse preparation modes."""

    def forward(self, x: Tensor, mode: str = "full", previous: CSA2State | None = None) -> tuple[Tensor, CSA2State]:
        if mode == "full":
            keys, values, _ = self.compress(x)
            indices, valid = self._global_indices(x, keys)
        elif mode == "reindex" and previous is not None:
            keys, values = previous.keys, previous.values
            indices, valid = self._global_indices(x, keys)
        elif mode == "reuse" and previous is not None:
            keys, values, indices, valid = previous.keys, previous.values, previous.indices, previous.valid
        else:
            raise ValueError("reindex and reuse need the preceding CSA2State")
        q = self.q(x).view(x.size(0), x.size(1), self.heads, self.width)
        y = attend_selected(q, keys, values, indices, valid)
        return self.out(y.reshape_as(x)), CSA2State(keys, values, indices, valid)


if __name__ == "__main__":
    x = torch.randn(2, 16, 32)
    for model in (KimiDeltaAttention(32), MixtureOfBlockAttention(32)):
        result = model(x)
        assert result.shape == x.shape and torch.isfinite(result).all()
    assert DeepSeekSparseAttention(32)(x).shape == x.shape
    assert CompressedSparseAttention(32)(x).shape == x.shape
    assert HeavilyCompressedAttention(32, block_size=8)(x).shape == x.shape
    assert QwenSparseAttention(32)(x).shape == x.shape
    layer = CSA2Layer(32)
    y, state = layer(x, "full")
    assert layer(y, "reindex", state)[0].shape == x.shape
    assert layer(y, "reuse", state)[0].shape == x.shape
