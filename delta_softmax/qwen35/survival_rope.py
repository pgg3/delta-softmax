from __future__ import annotations

import torch
import torch.nn as nn

from delta_softmax.qwen35.kernels_triton import can_use_triton_streaming_positions, triton_compute_streaming_positions


def rotate_half_qwen(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class _FastPartialRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        rotary_dim: int,
        attention_scaling: float,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        half = rotary_dim // 2
        freqs = positions.float().unsqueeze(-1) * inv_freq.to(device=positions.device, dtype=torch.float32)
        cos = freqs.cos()
        sin = freqs.sin()
        if attention_scaling != 1.0:
            cos = cos * float(attention_scaling)
            sin = sin * float(attention_scaling)

        x1 = x[..., :half].float()
        x2 = x[..., half:rotary_dim].float()
        out = torch.empty_like(x)
        out[..., :half] = (x1 * cos - x2 * sin).to(orig_dtype)
        out[..., half:rotary_dim] = (x2 * cos + x1 * sin).to(orig_dtype)
        if rotary_dim < x.size(-1):
            out[..., rotary_dim:] = x[..., rotary_dim:]

        ctx.save_for_backward(cos, sin)
        ctx.rotary_dim = rotary_dim
        ctx.orig_dtype = orig_dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        cos, sin = ctx.saved_tensors
        rotary_dim = ctx.rotary_dim
        half = rotary_dim // 2
        orig_dtype = ctx.orig_dtype

        dy1 = grad_out[..., :half].float()
        dy2 = grad_out[..., half:rotary_dim].float()
        dx = torch.empty_like(grad_out, dtype=orig_dtype)
        dx[..., :half] = (dy1 * cos + dy2 * sin).to(orig_dtype)
        dx[..., half:rotary_dim] = (dy2 * cos - dy1 * sin).to(orig_dtype)
        if rotary_dim < grad_out.size(-1):
            dx[..., rotary_dim:] = grad_out[..., rotary_dim:].to(orig_dtype)
        return dx, None, None, None, None


class PartialSurvivalRotaryEmbedding(nn.Module):
    """Exact Qwen3.5 Partial-RoPE (first rotary_dim channels rotated, rest passed through)
    driven by Survival-Time RoPE hole-free monotonic clocks with 0-origin parity at step 0."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        head_dim: int = 256,
        partial_rotary_factor: float = 0.25,
        rope_theta: float = 10000000.0,
        attention_scaling: float = 1.0,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.partial_rotary_factor = float(partial_rotary_factor)
        self.rotary_dim = int(round(self.head_dim * self.partial_rotary_factor))
        if self.rotary_dim <= 0 or self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be positive even integer, got {self.rotary_dim}")
        self.rope_theta = float(rope_theta)
        self.attention_scaling = float(attention_scaling)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.int64).float() / float(self.rotary_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def apply_partial_rope(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Applies partial RoPE to x: [B, H, N, head_dim] using positions: [B, H, N] (float32)."""
        if x.size(2) == 0:
            return x
        if not positions.requires_grad:
            return _FastPartialRoPEFn.apply(x, positions, self.inv_freq, self.rotary_dim, self.attention_scaling)
        orig_dtype = x.dtype
        freqs = torch.einsum("bhn,d->bhnd", positions.float(), self.inv_freq.to(positions.device).float())
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling

        x_rot = x[..., : self.rotary_dim].float()
        x_pass = x[..., self.rotary_dim :]
        rotated = (x_rot * cos) + (rotate_half_qwen(x_rot) * sin)
        return torch.cat([rotated.to(orig_dtype), x_pass], dim=-1)


def compute_streaming_positions(
    clock_mode: str,
    active_orig_pages: list[int],
    active_log_mass: torch.Tensor,
    block_size: int,
    tail_len: int,
    chunk_len: int,
    total_seen_before_chunk: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes 0-origin positions (pos_blocks, pos_tail, pos_query) for [B, H_kv, ...].

    When log_mass == 0 (full survival m=1.0 and no evicted blocks), survival_rope and
    intra_unit_survival_rope produce [0, 1, 2, ..., T-1] bit-identical to wall_rope!
    """
    h_kv = active_log_mass.size(1)
    n_act = len(active_orig_pages)
    if active_log_mass.device == device and can_use_triton_streaming_positions(
        clock_mode, active_log_mass, block_size, batch_size, n_act
    ):
        return triton_compute_streaming_positions(
            clock_mode=clock_mode,
            active_log_mass=active_log_mass,
            block_size=block_size,
            tail_len=tail_len,
            chunk_len=chunk_len,
        )

    intra = torch.arange(block_size, device=device, dtype=torch.float32)

    if clock_mode == "wall_rope":
        if n_act > 0:
            orig_t = torch.tensor(active_orig_pages, device=device, dtype=torch.float32)
            pos_blk_1d = (orig_t[:, None] * float(block_size) + intra[None, :]).reshape(-1)
            pos_blocks = pos_blk_1d.view(1, 1, -1).expand(batch_size, h_kv, -1)
        else:
            pos_blocks = torch.empty((batch_size, h_kv, 0), device=device, dtype=torch.float32)

        tail_start = total_seen_before_chunk - tail_len
        pos_tail = (
            torch.arange(tail_start, total_seen_before_chunk, device=device, dtype=torch.float32)
            .view(1, 1, tail_len)
            .expand(batch_size, h_kv, tail_len)
        )
        pos_query = (
            torch.arange(total_seen_before_chunk, total_seen_before_chunk + chunk_len, device=device, dtype=torch.float32)
            .view(1, 1, chunk_len)
            .expand(batch_size, h_kv, chunk_len)
        )
        return pos_blocks, pos_tail, pos_query

    if active_log_mass.ndim == 2:
        masses = torch.exp(active_log_mass.float()).transpose(0, 1).unsqueeze(0).expand(batch_size, h_kv, n_act)
    else:
        masses = torch.exp(active_log_mass.float())

    if n_act > 0:
        page_spans = masses * float(block_size)
        zero_col = torch.zeros((batch_size, h_kv, 1), device=device, dtype=torch.float32)
        prefix_excl = torch.cat([zero_col, torch.cumsum(page_spans, dim=-1)], dim=-1)
        page_starts = prefix_excl[:, :, :-1]
        total_hist_span = prefix_excl[:, :, -1:]

        if clock_mode == "soft_mass_rope":
            intra_offsets = masses.unsqueeze(-1) * intra.view(1, 1, 1, block_size)
            pos_blocks = (page_starts.unsqueeze(-1) + intra_offsets).reshape(batch_size, h_kv, n_act * block_size)
        elif clock_mode in ("intra_unit_survival_rope", "survival_rope"):
            p_idx = torch.arange(n_act, device=device, dtype=torch.float32).view(1, 1, n_act) * float(block_size)
            mono_starts = torch.cummax(page_starts - p_idx, dim=-1).values + p_idx
            pos_blocks = (mono_starts.unsqueeze(-1) + intra.view(1, 1, 1, block_size)).reshape(
                batch_size, h_kv, n_act * block_size
            )
            total_hist_span = torch.maximum(total_hist_span, mono_starts[:, :, -1:] + float(block_size))
        else:
            raise ValueError(f"Unsupported clock_mode: {clock_mode!r}")
    else:
        pos_blocks = torch.empty((batch_size, h_kv, 0), device=device, dtype=torch.float32)
        total_hist_span = torch.zeros((batch_size, h_kv, 1), device=device, dtype=torch.float32)

    if tail_len > 0:
        t_off = torch.arange(tail_len, device=device, dtype=torch.float32).view(1, 1, tail_len)
        pos_tail = total_hist_span + t_off
    else:
        pos_tail = torch.empty((batch_size, h_kv, 0), device=device, dtype=torch.float32)

    q_base = total_hist_span + float(tail_len)
    if chunk_len == 1:
        pos_query = q_base
    elif chunk_len > 0:
        q_off = torch.arange(chunk_len, device=device, dtype=torch.float32).view(1, 1, chunk_len)
        pos_query = q_base + q_off
    else:
        pos_query = torch.empty((batch_size, h_kv, 0), device=device, dtype=torch.float32)

    return pos_blocks, pos_tail, pos_query
