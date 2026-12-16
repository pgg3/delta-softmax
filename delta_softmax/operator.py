"""Clean-room PyTorch implementation of Delta-Softmax Attention.

Reference operator covering:
1. Stiefel orthogonal erase projections and rectified write gates;
2. Thresholded cosine spherical-cap kernel with online non-local q99 adaptive floor;
3. Page-aligned aggregation (B = 16) with Soft Read (parallel training) and
   Hard Evict (physical page removal at streaming inference);
4. Survival-Time RoPE hole-free monotonic position clocks.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def stiefel_polar_project(weight: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """Projects row vectors onto the Stiefel manifold via Newton-Schulz polar iteration."""
    with torch.amp.autocast(device_type=weight.device.type, enabled=False):
        wf = weight.float()
        gram0 = torch.matmul(wf, wf.transpose(-1, -2))
        gershgorin_max = gram0.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        x = wf / torch.sqrt(gershgorin_max)
        for _ in range(iters):
            gram = torch.matmul(x, x.transpose(-1, -2))
            x = 1.5 * x - 0.5 * torch.matmul(gram, x)
    return x.to(dtype=weight.dtype)


def rectified_write_gate(raw_gamma: torch.Tensor, gamma_floor: float = 0.15) -> torch.Tensor:
    """Zero-drift rectified write gate allowing exact gamma = 0 persistent immunity."""
    sig = torch.sigmoid(raw_gamma)
    if gamma_floor <= 0.0:
        return sig
    return ((sig - float(gamma_floor)) / (1.0 - float(gamma_floor))).clamp(0.0, 1.0)


def _linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    dt = torch.promote_types(x.dtype, weight.dtype)
    return F.linear(x.to(dt), weight.to(dt)).float()


def apply_rotary_pos_emb(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Applies RoPE to x: [B, H, T, D] given per-head positions: [B, H, T]."""
    orig_dtype = x.dtype
    half = x.size(-1) // 2
    freqs = torch.einsum("bht,d->bhtd", positions.float(), inv_freq.to(positions.device, torch.float32))
    cos = freqs.cos()
    sin = freqs.sin()
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(orig_dtype)


@dataclass
class DeltaSoftmaxCache:
    """Streaming page-aligned KV state with Survival-Time RoPE clocks."""

    page_k: torch.Tensor          # [B, H_kv, P_active, block_size, D]
    page_v: torch.Tensor          # [B, H_kv, P_active, block_size, D]
    page_w: torch.Tensor          # [B, H_kv, P_active, D_e]
    page_gamma: torch.Tensor      # [B, H_kv, P_active]
    page_log_mass: torch.Tensor   # [B, H_kv, P_active]
    page_orig_idx: list[int]      # length P_active
    tail_k: torch.Tensor          # [B, H_kv, T_tail, D]
    tail_v: torch.Tensor          # [B, H_kv, T_tail, D]
    tail_w: torch.Tensor          # [B, H_kv, T_tail, D_e]
    tail_gamma: torch.Tensor      # [B, H_kv, T_tail]
    seen_tokens: int = 0

    @property
    def num_active_pages(self) -> int:
        return int(self.page_k.size(2))

    @property
    def num_active_tokens(self) -> int:
        return int(self.page_k.size(2) * self.page_k.size(3) + self.tail_k.size(2))


class SphericalCapEraseKernel(nn.Module):
    """Thresholded cosine spherical-cap erasure kernel for Delta-Softmax Attention."""

    def __init__(
        self,
        hidden_size: int,
        num_kv_heads: int,
        erase_dim: int = 64,
        block_size: int = 16,
        init_margin: float = 0.27,
        min_margin: float = 0.24,
        gamma_floor: float = 0.15,
        init_write_bias: float = 1.5,
        init_erase_scale: float = 4.0,
        init_beta_bias: float = -4.5,
        evict_eps: float = 0.01,
        stiefel_erase_proj: bool = True,
        use_key_salience: bool = True,
        erase_bias_max_norm: float = 0.35,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_kv_heads = int(num_kv_heads)
        self.erase_dim = int(erase_dim)
        self.block_size = int(block_size)
        self.min_margin = float(min_margin)
        self.gamma_floor = float(gamma_floor)
        self.evict_eps = float(evict_eps)
        self.log_evict_eps = math.log(max(1e-12, float(evict_eps)))
        self.stiefel_erase_proj = bool(stiefel_erase_proj)
        self.use_key_salience = bool(use_key_salience)
        self.erase_bias_max_norm = float(erase_bias_max_norm)
        self._eval_proj_cache: tuple[tuple[int, int, int, int, torch.device, torch.dtype], torch.Tensor, torch.Tensor] | None = None
        self._register_load_state_dict_pre_hook(lambda *_: setattr(self, "_eval_proj_cache", None))

        proj_dim = self.num_kv_heads * self.erase_dim
        self.w_q_erase = nn.Linear(self.hidden_size, proj_dim, bias=self.stiefel_erase_proj)
        self.w_k_erase = nn.Linear(self.hidden_size, proj_dim, bias=self.stiefel_erase_proj)
        self.erase_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        self.write_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        self.salience_gate = (
            nn.Linear(self.hidden_size, self.num_kv_heads, bias=False) if self.use_key_salience else None
        )

        span = max(1e-6, 1.0 - self.min_margin)
        prob = min(max((float(init_margin) - self.min_margin) / span, 1e-6), 1.0 - 1e-6)
        raw_m = math.log(prob / (1.0 - prob))
        self.raw_margin = nn.Parameter(torch.full((self.num_kv_heads,), raw_m, dtype=torch.float32))
        self.erase_bias = nn.Parameter(torch.full((1, self.num_kv_heads, 1), float(init_beta_bias), dtype=torch.float32))
        self.write_bias = nn.Parameter(torch.full((1, self.num_kv_heads, 1), float(init_write_bias), dtype=torch.float32))
        self.log_erase_scale = nn.Parameter(
            torch.full((1, self.num_kv_heads, 1), math.log(max(1e-6, float(init_erase_scale))), dtype=torch.float32)
        )
        self.salience_bias = (
            nn.Parameter(torch.zeros((1, self.num_kv_heads, 1), dtype=torch.float32))
            if self.use_key_salience
            else None
        )
        self.register_buffer(
            "adaptive_min_margin",
            torch.full((self.num_kv_heads,), self.min_margin, dtype=torch.float32),
            persistent=True,
        )

    def train(self, mode: bool = True) -> SphericalCapEraseKernel:
        self._eval_proj_cache = None
        return super().train(mode)

    def _apply(self, fn):
        self._eval_proj_cache = None
        return super()._apply(fn)

    def _effective_erase_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.stiefel_erase_proj:
            return self.w_q_erase.weight, self.w_k_erase.weight
        use_cache = not self.training and not torch.is_grad_enabled()
        wq_p, wk_p = self.w_q_erase.weight, self.w_k_erase.weight
        key = (wq_p.data_ptr(), wq_p._version, wk_p.data_ptr(), wk_p._version, wq_p.device, wq_p.dtype)
        if use_cache and self._eval_proj_cache is not None and self._eval_proj_cache[0] == key:
            return self._eval_proj_cache[1], self._eval_proj_cache[2]
        h_kv, d_e, d_h = self.num_kv_heads, self.erase_dim, self.hidden_size
        wq_3d = wq_p.view(h_kv, d_e, d_h)
        wk_3d = wk_p.view(h_kv, d_e, d_h)
        q_ortho, k_ortho = stiefel_polar_project(torch.cat([wq_3d, wk_3d], dim=0), iters=5).chunk(2, dim=0)
        wq = q_ortho.reshape(h_kv * d_e, d_h)
        wk = k_ortho.reshape(h_kv * d_e, d_h)
        if use_cache:
            self._eval_proj_cache = (key, wq.detach(), wk.detach())
        return wq, wk

    def _clamp_bias(self, bias: torch.Tensor | None) -> torch.Tensor | None:
        if bias is None:
            return None
        bf = bias.float().view(self.num_kv_heads, self.erase_dim)
        if self.erase_bias_max_norm <= 0.0:
            return bf.reshape(-1)
        bn = bf.norm(p=2.0, dim=-1, keepdim=True)
        scale = torch.clamp(self.erase_bias_max_norm / bn.clamp_min(1e-12), max=1.0)
        return (bf * scale).reshape(-1)

    def kappa(self) -> torch.Tensor:
        """Per-head cosine threshold kappa_h in [min_margin, 1)."""
        floor = torch.maximum(self.adaptive_min_margin, torch.full_like(self.adaptive_min_margin, self.min_margin))
        return floor + (1.0 - floor) * torch.sigmoid(self.raw_margin.clamp(-6.0, 6.0))

    def project_erase_signals(
        self,
        hidden_states: torch.Tensor,
        beta_multiplier: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects hidden states into unit erase queries u_t, page keys w_t, rates beta_t, and write gates gamma_t."""
        bsz, seq_len, _ = hidden_states.shape
        h_kv, d_e = self.num_kv_heads, self.erase_dim
        wq, wk = self._effective_erase_weights()

        u_raw = _linear_fp32(hidden_states, wq)
        w_raw = _linear_fp32(hidden_states, wk)
        bq = self._clamp_bias(self.w_q_erase.bias)
        bk = self._clamp_bias(self.w_k_erase.bias)
        if bq is not None:
            u_raw = u_raw + bq
        if bk is not None:
            w_raw = w_raw + bk
        u_raw = u_raw.view(bsz, seq_len, h_kv, d_e).transpose(1, 2)
        w_raw = w_raw.view(bsz, seq_len, h_kv, d_e).transpose(1, 2)

        u = F.normalize(u_raw, p=2.0, dim=-1, eps=1e-6)
        if self.salience_gate is not None and self.salience_bias is not None:
            w_dir = F.normalize(w_raw, p=2.0, dim=-1, eps=1e-6)
            sal_lin = _linear_fp32(hidden_states, self.salience_gate.weight)
            sal = F.softplus(sal_lin.transpose(1, 2) + self.salience_bias.float())
            w_tok = sal.unsqueeze(-1) * w_dir
        else:
            w_tok = w_raw

        scale = self.log_erase_scale.float().exp().clamp(max=50.0)
        erase_lin = _linear_fp32(hidden_states, self.erase_gate.weight)
        beta = (
            scale
            * F.softplus(erase_lin.transpose(1, 2) + self.erase_bias.float())
            * float(beta_multiplier)
        )
        write_lin = _linear_fp32(hidden_states, self.write_gate.weight)
        gamma = rectified_write_gate(
            write_lin.transpose(1, 2) + self.write_bias.float(),
            gamma_floor=self.gamma_floor,
        )
        return u, w_tok, beta, gamma

    def compute_parallel_page_log_mass(
        self,
        u: torch.Tensor,
        w_tok: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes cumulative page survival log-mass M_{h,p->t} <= 0 for all (page p, query t)."""
        bsz, h_kv, seq_len, d_e = u.shape
        blk = self.block_size
        n_pages = seq_len // blk
        if n_pages == 0:
            empty_pm = u.new_zeros((bsz, h_kv, 0, seq_len), dtype=torch.float32)
            empty_end = u.new_zeros((bsz, h_kv, 0), dtype=torch.float32)
            return empty_pm, empty_end

        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            used = n_pages * blk
            w_pages = F.normalize(
                w_tok.float()[:, :, :used, :].view(bsz, h_kv, n_pages, blk, d_e).sum(dim=3), p=2.0, dim=-1, eps=1e-6
            )
            g_pages = gamma.float()[:, :, :used].view(bsz, h_kv, n_pages, blk).mean(dim=3)

            sim = torch.matmul(w_pages, u.float().transpose(-1, -2))  # [B, H_kv, P, T]
            kap = self.kappa().float().view(1, h_kv, 1, 1)
            hinge = (F.relu(sim - kap) / (1.0 - kap).clamp_min(1e-4)).square()

            p_idx = torch.arange(n_pages, device=u.device).view(1, 1, n_pages, 1)
            t_idx = torch.arange(seq_len, device=u.device).view(1, 1, 1, seq_len)
            after_close = t_idx > ((p_idx + 1) * blk - 1)

            step_damage = torch.where(after_close, g_pages.unsqueeze(-1) * beta.float().unsqueeze(2) * hinge, 0.0)
            page_log_mass = -torch.cumsum(step_damage, dim=-1)
        return page_log_mass, page_log_mass[..., -1]


class DeltaSoftmaxAttention(nn.Module):
    """Multi-head / Grouped-Query Attention equipped with Delta-Softmax key-selective erasure."""

    def __init__(
        self,
        hidden_size: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        erase_dim: int = 64,
        block_size: int = 16,
        evict_eps: float = 0.01,
        rope_theta: float = 10000.0,
        use_survival_rope: bool = True,
    ) -> None:
        super().__init__()
        if num_q_heads % num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        self.hidden_size = int(hidden_size)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.num_kv_groups = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.use_survival_rope = bool(use_survival_rope)

        self.q_proj = nn.Linear(hidden_size, num_q_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.kernel = SphericalCapEraseKernel(
            hidden_size=hidden_size,
            num_kv_heads=num_kv_heads,
            erase_dim=erase_dim,
            block_size=block_size,
            evict_eps=evict_eps,
        )
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def init_empty_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> DeltaSoftmaxCache:
        h_kv, d, blk, d_e = self.num_kv_heads, self.head_dim, self.block_size, self.kernel.erase_dim
        return DeltaSoftmaxCache(
            page_k=torch.empty((batch_size, h_kv, 0, blk, d), device=device, dtype=dtype),
            page_v=torch.empty((batch_size, h_kv, 0, blk, d), device=device, dtype=dtype),
            page_w=torch.empty((batch_size, h_kv, 0, d_e), device=device, dtype=torch.float32),
            page_gamma=torch.empty((batch_size, h_kv, 0), device=device, dtype=torch.float32),
            page_log_mass=torch.empty((batch_size, h_kv, 0), device=device, dtype=torch.float32),
            page_orig_idx=[],
            tail_k=torch.empty((batch_size, h_kv, 0, d), device=device, dtype=dtype),
            tail_v=torch.empty((batch_size, h_kv, 0, d), device=device, dtype=dtype),
            tail_w=torch.empty((batch_size, h_kv, 0, d_e), device=device, dtype=torch.float32),
            tail_gamma=torch.empty((batch_size, h_kv, 0), device=device, dtype=torch.float32),
            seen_tokens=0,
        )

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q_raw = self.q_proj(x).view(bsz, seq_len, self.num_q_heads, self.head_dim)
        k_raw = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q_raw.to(self.q_norm.weight.dtype)).to(x.dtype).transpose(1, 2)
        k = self.k_norm(k_raw.to(self.k_norm.weight.dtype)).to(x.dtype).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def forward_parallel(
        self,
        x: torch.Tensor,
        read_mode: str = "soft",
        beta_multiplier: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Parallel sequence forward supporting both Soft Read and Hard Evict evaluation."""
        if read_mode not in ("soft", "hard"):
            raise ValueError(f"Unsupported read_mode={read_mode!r}, expected 'soft' or 'hard'")
        bsz, seq_len, _ = x.shape
        q, k, v = self._project_qkv(x)
        u, w_tok, beta, gamma = self.kernel.project_erase_signals(x, beta_multiplier=beta_multiplier)
        page_lm, end_lm = self.kernel.compute_parallel_page_log_mass(u, w_tok, beta, gamma)

        n_pages = page_lm.size(2)
        blk = self.block_size
        tok_bias = q.new_zeros((bsz, self.num_kv_heads, seq_len, seq_len), dtype=torch.float32)
        dead_pages: torch.Tensor | None = None
        if n_pages > 0:
            p_idx = torch.arange(n_pages, device=x.device).view(1, 1, n_pages, 1)
            t_idx = torch.arange(seq_len, device=x.device).view(1, 1, 1, seq_len)
            closed_before_t = ((p_idx + 1) * blk) <= t_idx
            dead_pages = closed_before_t & (page_lm.amax(dim=1, keepdim=True) < self.kernel.log_evict_eps)
            eff_page_lm = page_lm.masked_fill(dead_pages, float("-inf")) if read_mode == "hard" else page_lm
            expanded = eff_page_lm.unsqueeze(3).expand(bsz, self.num_kv_heads, n_pages, blk, seq_len)
            expanded = expanded.reshape(bsz, self.num_kv_heads, n_pages * blk, seq_len).transpose(-1, -2)
            tok_bias[:, :, :, : n_pages * blk] = expanded

        scale = 1.0 / math.sqrt(self.head_dim)
        v_rep = v.repeat_interleave(self.num_kv_groups, dim=1)
        bias_rep = tok_bias.repeat_interleave(self.num_kv_groups, dim=1)
        causal = torch.triu(torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool), diagonal=1)

        if self.use_survival_rope and read_mode == "hard" and dead_pages is not None and bool(dead_pages.any()):
            p_ceil = (seq_len + blk - 1) // blk
            alive_tp = (~dead_pages.squeeze(1)).transpose(1, 2).float()
            if p_ceil > n_pages:
                alive_tp = F.pad(alive_tp, (0, p_ceil - n_pages), value=1.0)
            intra = torch.arange(blk, device=x.device, dtype=torch.float32).view(1, blk)
            batch_outs: list[torch.Tensor] = []
            for b in range(bsz):
                a_bt = alive_tp[b]
                changes = (a_bt[1:] != a_bt[:-1]).any(dim=-1)
                bounds = [0, *(int(i) + 1 for i in torch.nonzero(changes, as_tuple=False).squeeze(-1).tolist()), seq_len]
                seg_outs: list[torch.Tensor] = []
                for t0, t1 in zip(bounds[:-1], bounds[1:]):
                    spans = a_bt[t0] * float(blk)
                    starts = torch.cumsum(spans, dim=0) - spans
                    pos_1d = (starts.unsqueeze(1) + intra).reshape(-1)[:t1]
                    pos_q_seg = pos_1d[t0:t1].view(1, 1, t1 - t0).expand(1, self.num_q_heads, t1 - t0)
                    pos_k_seg = pos_1d.view(1, 1, t1).expand(1, self.num_kv_heads, t1)
                    q_seg = apply_rotary_pos_emb(q[b : b + 1, :, t0:t1], pos_q_seg, self.inv_freq)
                    k_seg = apply_rotary_pos_emb(k[b : b + 1, :, :t1], pos_k_seg, self.inv_freq).repeat_interleave(
                        self.num_kv_groups, dim=1
                    )
                    sc_seg = torch.matmul(q_seg.float(), k_seg.float().transpose(-1, -2)) * scale + bias_rep[b : b + 1, :, t0:t1, :t1]
                    sc_seg = sc_seg.masked_fill(causal[t0:t1, :t1].view(1, 1, t1 - t0, t1), float("-inf"))
                    pr_seg = torch.softmax(sc_seg, dim=-1).to(v_rep.dtype)
                    seg_outs.append(torch.matmul(pr_seg, v_rep[b : b + 1, :, :t1]))
                batch_outs.append(torch.cat(seg_outs, dim=2))
            out = torch.cat(batch_outs, dim=0).transpose(1, 2).reshape(bsz, seq_len, -1)
            return self.o_proj(out), end_lm

        pos = torch.arange(seq_len, device=x.device, dtype=torch.float32).view(1, 1, seq_len)
        q_rot = apply_rotary_pos_emb(q, pos.expand(bsz, self.num_q_heads, seq_len), self.inv_freq)
        k_rot = apply_rotary_pos_emb(k, pos.expand(bsz, self.num_kv_heads, seq_len), self.inv_freq)
        k_rep = k_rot.repeat_interleave(self.num_kv_groups, dim=1)

        scores = torch.matmul(q_rot.float(), k_rep.float().transpose(-1, -2)) * scale + bias_rep
        scores = scores.masked_fill(causal.view(1, 1, seq_len, seq_len), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
        out = torch.matmul(probs, v_rep).transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(out), end_lm

    @torch.no_grad()
    def forward_step_cached(
        self,
        x_step: torch.Tensor,
        cache: DeltaSoftmaxCache,
        beta_multiplier: float = 1.0,
    ) -> tuple[torch.Tensor, DeltaSoftmaxCache]:
        """Single-token streaming step that physically evicts pages once survival falls below evict_eps."""
        if x_step.size(1) != 1:
            raise ValueError("forward_step_cached expects a single-token step [B, 1, D]")
        bsz = x_step.size(0)
        if bsz != 1:
            raise ValueError("forward_step_cached with physical page eviction requires batch_size == 1")
        blk = self.block_size
        q, k, v = self._project_qkv(x_step)
        u, w_tok, beta, gamma = self.kernel.project_erase_signals(x_step, beta_multiplier=beta_multiplier)

        page_k, page_v = cache.page_k, cache.page_v
        page_w, page_g, page_lm = cache.page_w, cache.page_gamma, cache.page_log_mass
        orig_idx = list(cache.page_orig_idx)

        # 1. Apply key-selective erasure damage from current u_t onto all surviving closed pages
        if page_k.size(2) > 0:
            with torch.amp.autocast(device_type=u.device.type, enabled=False):
                sim = torch.matmul(page_w.float(), u.float().transpose(-1, -2)).squeeze(-1)  # [B, H_kv, P]
                kap = self.kernel.kappa().float().view(1, self.num_kv_heads, 1)
                hinge = (F.relu(sim - kap) / (1.0 - kap).clamp_min(1e-4)).square()
                page_lm = page_lm.float() - page_g.float() * beta.float() * hinge

            # Physical eviction: drop pages where all heads fell below evict_eps
            keep_mask = (page_lm.amax(dim=(0, 1)) >= self.kernel.log_evict_eps)
            if not bool(keep_mask.all()):
                keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
                page_k = page_k.index_select(2, keep_idx)
                page_v = page_v.index_select(2, keep_idx)
                page_w = page_w.index_select(2, keep_idx)
                page_g = page_g.index_select(2, keep_idx)
                page_lm = page_lm.index_select(2, keep_idx)
                orig_idx = [orig_idx[int(i)] for i in keep_idx.tolist()]

        # 2. Append current token to open tail
        tail_k = torch.cat([cache.tail_k, k], dim=2)
        tail_v = torch.cat([cache.tail_v, v], dim=2)
        tail_w = torch.cat([cache.tail_w, w_tok], dim=2)
        tail_g = torch.cat([cache.tail_gamma, gamma], dim=2)
        t_len = tail_k.size(2)
        n_act = page_k.size(2)

        # 3. Compute Survival-Time RoPE positions over surviving pages + open tail
        intra = torch.arange(blk, device=x_step.device, dtype=torch.float32)
        if self.use_survival_rope:
            if n_act > 0:
                page_starts = (torch.arange(n_act, device=x_step.device, dtype=torch.float32) * float(blk)).view(1, 1, n_act, 1)
                pos_pages = (page_starts + intra.view(1, 1, 1, blk)).expand(bsz, self.num_kv_heads, n_act, blk).reshape(bsz, self.num_kv_heads, n_act * blk)
            else:
                pos_pages = torch.empty((bsz, self.num_kv_heads, 0), device=x_step.device, dtype=torch.float32)
            base_tail = float(n_act * blk)
            pos_tail = (base_tail + torch.arange(t_len, device=x_step.device, dtype=torch.float32)).view(1, 1, t_len).expand(bsz, self.num_kv_heads, t_len)
            pos_q_kv = pos_tail[:, :, -1:]
        else:
            if n_act > 0:
                orig_t = torch.tensor(orig_idx, device=x_step.device, dtype=torch.float32).view(1, 1, n_act, 1)
                pos_pages = (orig_t * float(blk) + intra.view(1, 1, 1, blk)).expand(bsz, self.num_kv_heads, n_act, blk).reshape(bsz, self.num_kv_heads, n_act * blk)
            else:
                pos_pages = torch.empty((bsz, self.num_kv_heads, 0), device=x_step.device, dtype=torch.float32)
            tail_start = cache.seen_tokens - (t_len - 1)
            pos_tail = torch.arange(tail_start, tail_start + t_len, device=x_step.device, dtype=torch.float32).view(1, 1, t_len).expand(bsz, self.num_kv_heads, t_len)
            pos_q_kv = pos_tail[:, :, -1:]

        k_flat = torch.cat([page_k.reshape(bsz, self.num_kv_heads, n_act * blk, self.head_dim), tail_k], dim=2)
        v_flat = torch.cat([page_v.reshape(bsz, self.num_kv_heads, n_act * blk, self.head_dim), tail_v], dim=2)
        pos_all = torch.cat([pos_pages, pos_tail], dim=2)

        bias_pages = page_lm.unsqueeze(-1).expand(bsz, self.num_kv_heads, n_act, blk).reshape(bsz, self.num_kv_heads, n_act * blk)
        bias_tail = torch.zeros((bsz, self.num_kv_heads, t_len), device=x_step.device, dtype=torch.float32)
        bias_all = torch.cat([bias_pages, bias_tail], dim=2)

        q_rot = apply_rotary_pos_emb(q, pos_q_kv.repeat_interleave(self.num_kv_groups, dim=1), self.inv_freq)
        k_rot = apply_rotary_pos_emb(k_flat, pos_all, self.inv_freq).repeat_interleave(self.num_kv_groups, dim=1)
        v_rep = v_flat.repeat_interleave(self.num_kv_groups, dim=1)
        bias_rep = bias_all.repeat_interleave(self.num_kv_groups, dim=1).unsqueeze(2)

        scores = torch.matmul(q_rot.float(), k_rot.float().transpose(-1, -2)) / math.sqrt(self.head_dim) + bias_rep
        probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
        out = self.o_proj(torch.matmul(probs, v_rep).transpose(1, 2).reshape(bsz, 1, -1))

        # 4. Close tail into a new physical page if tail reached block_size
        new_seen = cache.seen_tokens + 1
        if t_len == blk:
            w_new = F.normalize(tail_w.sum(dim=2, keepdim=True), p=2.0, dim=-1, eps=1e-6)
            g_new = tail_g.mean(dim=2, keepdim=True)
            lm_new = torch.zeros((bsz, self.num_kv_heads, 1), device=x_step.device, dtype=torch.float32)
            page_k = torch.cat([page_k, tail_k.unsqueeze(2)], dim=2)
            page_v = torch.cat([page_v, tail_v.unsqueeze(2)], dim=2)
            page_w = torch.cat([page_w, w_new], dim=2)
            page_g = torch.cat([page_g, g_new], dim=2)
            page_lm = torch.cat([page_lm, lm_new], dim=2)
            orig_idx.append((new_seen // blk) - 1)
            empty_t = self.init_empty_cache(bsz, x_step.device, x_step.dtype)
            tail_k, tail_v, tail_w, tail_g = empty_t.tail_k, empty_t.tail_v, empty_t.tail_w, empty_t.tail_gamma

        next_cache = DeltaSoftmaxCache(
            page_k=page_k,
            page_v=page_v,
            page_w=page_w,
            page_gamma=page_g,
            page_log_mass=page_lm,
            page_orig_idx=orig_idx,
            tail_k=tail_k,
            tail_v=tail_v,
            tail_w=tail_w,
            tail_gamma=tail_g,
            seen_tokens=new_seen,
        )
        return out, next_cache
