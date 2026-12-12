from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, repeat_kv

from delta_softmax.qwen35.config import Qwen35DeltaSoftmaxConfig
from delta_softmax.qwen35.kernels_metal import (
    HAS_MPS_SHADER,
    metal_gather_partial_rope_kv_bf16,
    metal_paged_ckv_flash_decode_d256,
    metal_rmsnorm_1plw_bf16,
)
from delta_softmax.qwen35.kernels_triton import (
    can_use_triton_chunk_flash,
    can_use_triton_fused_1tok_decode,
    can_use_triton_kv_gather,
    can_use_triton_paged_flash_decode,
    can_use_triton_paged_step_damage_1tok,
    can_use_triton_qk_rmsnorm,
    can_use_triton_sidecar_post,
    compute_spherical_cap_step_damage,
    fused_chunk_spherical_cap_log_mass,
    online_softmax_tile_step,
    triton_aggregate_single_tail_page,
    triton_chunk_page_flash_attn,
    triton_fused_1tok_ckv_decode,
    triton_gather_partial_rope_kv,
    triton_paged_ckv_flash_decode,
    triton_paged_step_damage_1tok,
    triton_qk_rmsnorm_1plw_transpose,
    triton_sidecar_post_fwd,
)
from delta_softmax.qwen35.quant_loader import LoRALinear
from delta_softmax.qwen35.static_pool import StaticLayerPoolView
from delta_softmax.qwen35.survival_rope import PartialSurvivalRotaryEmbedding, compute_streaming_positions

ONLINE_PAGE_TILE = 64
INFER_PAGE_TILE = 512


def _online_gqa_softmax_tile_step(
    m_acc: torch.Tensor,
    l_acc: torch.Tensor,
    o_acc: torch.Tensor,
    scores_tile: torch.Tensor,
    v_kv_tile: torch.Tensor,
    num_kv_heads: int,
    num_kv_groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-repeat_kv online softmax step: multiplies grouped probabilities directly against [B, H_kv, N, D] V."""
    bsz, h_q, q_len, n_len = scores_tile.shape
    tile_max = scores_tile.amax(dim=-1, keepdim=True)
    m_new = torch.maximum(m_acc, tile_max)
    m_safe = torch.where(m_new == float("-inf"), 0.0, m_new)
    m_prev_safe = torch.where(m_acc == float("-inf"), m_safe, m_acc)
    alpha = torch.exp(m_prev_safe - m_safe)
    probs_unnorm = torch.where(scores_tile > float("-inf"), torch.exp(scores_tile - m_safe), 0.0)
    l_new = l_acc * alpha + probs_unnorm.sum(dim=-1, keepdim=True)
    probs_grp = probs_unnorm.reshape(bsz, num_kv_heads, num_kv_groups * q_len, n_len)
    wv = torch.matmul(probs_grp.to(v_kv_tile.dtype), v_kv_tile).float().reshape(bsz, h_q, q_len, v_kv_tile.size(-1))
    o_new = o_acc * alpha + wv
    return m_new, l_new, o_new


def encode_raw_margin(init_margin: float, min_margin: float = 0.0) -> float:
    if min_margin <= 0.0:
        clamped = max(-0.999, min(0.999, float(init_margin)))
        return 0.5 * math.log((1.0 + clamped) / (1.0 - clamped))
    span = 1.0 - float(min_margin)
    prob = (float(init_margin) - float(min_margin)) / max(span, 1e-8)
    prob = min(max(prob, 1e-6), 1.0 - 1e-6)
    return math.log(prob / (1.0 - prob))


def decode_margin(raw_margin: torch.Tensor, min_margin: float | torch.Tensor = 0.0) -> torch.Tensor:
    if isinstance(min_margin, torch.Tensor):
        clamped = raw_margin.clamp(-6.0, 6.0)
        return torch.where(
            min_margin <= 0.0,
            torch.tanh(raw_margin).clamp(min=-0.95, max=0.95),
            min_margin + (1.0 - min_margin) * torch.sigmoid(clamped),
        )
    if min_margin <= 0.0:
        return torch.tanh(raw_margin).clamp(min=-0.95, max=0.95)
    return float(min_margin) + (1.0 - float(min_margin)) * torch.sigmoid(raw_margin.clamp(-6.0, 6.0))


def stiefel_polar_project(w: torch.Tensor, iters: int = 5) -> torch.Tensor:
    with torch.amp.autocast(device_type=w.device.type, enabled=False):
        wf = w.float()
        gram0 = torch.matmul(wf, wf.transpose(-1, -2))
        gershgorin_max = gram0.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-6)
        x = wf / torch.sqrt(gershgorin_max)
        for _ in range(iters):
            gram = torch.matmul(x, x.transpose(-1, -2))
            x = 1.5 * x - 0.5 * torch.matmul(gram, x)
    return x.to(dtype=w.dtype)


def rectified_write_gate(raw_g: torch.Tensor, gamma_floor: float = 0.0) -> torch.Tensor:
    sig = torch.sigmoid(raw_g)
    if gamma_floor <= 0.0:
        return sig
    return ((sig - float(gamma_floor)) / (1.0 - float(gamma_floor))).clamp(0.0, 1.0)




def aggregate_closed_pages(
    w_raw: torch.Tensor,
    gamma_tok: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, h_kv, tok_len, d_e = w_raw.shape
    n_pages = tok_len // block_size
    if n_pages == 0:
        return (
            w_raw.new_empty((bsz, h_kv, 0, d_e), dtype=torch.float32),
            gamma_tok.new_empty((bsz, h_kv, 0), dtype=torch.float32),
        )
    used = n_pages * block_size
    w_sum = w_raw[:, :, :used, :].reshape(bsz, h_kv, n_pages, block_size, d_e).sum(dim=3)
    w_hat = F.normalize(w_sum, p=2.0, dim=-1, eps=1e-6)
    g_mean = gamma_tok[:, :, :used].reshape(bsz, h_kv, n_pages, block_size).mean(dim=3)
    return w_hat, g_mean


def _clamp_erase_bias(
    bias: torch.Tensor | None,
    h_kv: int,
    d_e: int,
    max_norm: float,
) -> torch.Tensor | None:
    if bias is None:
        return None
    bf = bias.float().view(h_kv, d_e)
    if max_norm <= 0.0:
        return bf.reshape(-1)
    bn = bf.norm(p=2.0, dim=-1, keepdim=True)
    scale = torch.clamp(float(max_norm) / bn.clamp_min(1e-12), max=1.0)
    return (bf * scale).reshape(-1)


class SphericalCapSidecar(nn.Module):
    """Zero-drift spherical-cap key-selective erasure module for Qwen3.5 full-attention layers (0.38% parameters)."""

    _eff_min_margin: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        num_kv_heads: int,
        erase_dim: int = 128,
        block_size: int = 16,
        init_margin: float = 0.27,
        min_margin: float = 0.24,
        adaptive_margin_quantile: float = 0.0,
        adaptive_margin_momentum: float = 0.05,
        adaptive_nonlocal_dist: int = 128,
        erase_qk_corr_init: float = 0.88,
        stiefel_erase_proj: bool = True,
        use_key_salience: bool = True,
        gamma_floor: float = 0.15,
        init_write_bias: float = 1.5,
        init_erase_scale: float = 4.0,
        init_beta_bias: float = -4.5,
        zero_drift_weight: float = 0.05,
        zd_chunk_size: int = 2048,
        erase_bias_max_norm: float = 0.35,
        use_think_carrier: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_kv_heads = int(num_kv_heads)
        self.erase_dim = int(erase_dim)
        self.block_size = int(block_size)
        self.init_margin = float(init_margin)
        self.min_margin = float(min_margin)
        self.adaptive_margin_quantile = float(adaptive_margin_quantile)
        self.adaptive_margin_momentum = float(adaptive_margin_momentum)
        self.adaptive_nonlocal_dist = int(adaptive_nonlocal_dist)
        self.erase_qk_corr_init = float(erase_qk_corr_init)
        self.stiefel_erase_proj = bool(stiefel_erase_proj)
        self.use_key_salience = bool(use_key_salience)
        self.gamma_floor = float(gamma_floor)
        self.init_write_bias = float(init_write_bias)
        self.zero_drift_weight = float(zero_drift_weight)
        self.zd_chunk_size = int(zd_chunk_size)
        self.erase_bias_max_norm = float(erase_bias_max_norm)
        self.use_think_carrier = bool(use_think_carrier)
        self._eval_fused_proj_cache: tuple[Any, ...] | None = None
        self._register_load_state_dict_pre_hook(lambda *_: setattr(self, "_eval_fused_proj_cache", None))

        proj_dim = self.num_kv_heads * self.erase_dim
        gate_std = 1.0 / math.sqrt(self.hidden_size)

        self.w_q_erase = nn.Linear(self.hidden_size, proj_dim, bias=self.stiefel_erase_proj)
        self.w_k_erase = nn.Linear(self.hidden_size, proj_dim, bias=self.stiefel_erase_proj)
        self.erase_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        self.write_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False)
        self.salience_gate = nn.Linear(self.hidden_size, self.num_kv_heads, bias=False) if self.use_key_salience else None

        self.has_adaptive_floor = self.adaptive_margin_quantile > 0.0
        seed_floor = self.min_margin if self.min_margin > 0.0 else (0.24 if self.has_adaptive_floor else 0.0)
        if self.has_adaptive_floor:
            self.register_buffer(
                "adaptive_min_margin",
                torch.full((self.num_kv_heads,), seed_floor, dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer("_warmup_blend", torch.tensor([1.0], dtype=torch.float32), persistent=False)
            self.register_buffer("_warmup_start", torch.tensor([0.12], dtype=torch.float32), persistent=False)
            self.register_buffer("_floor_seeded", torch.zeros((1,), dtype=torch.bool), persistent=False)
        self.register_buffer("_eff_min_margin", torch.tensor([self.min_margin], dtype=torch.float32), persistent=False)
        self.reset_erase_projections(std=0.02)
        nn.init.normal_(self.erase_gate.weight, mean=0.0, std=gate_std)
        nn.init.normal_(self.write_gate.weight, mean=0.0, std=gate_std)
        if self.salience_gate is not None:
            nn.init.normal_(self.salience_gate.weight, mean=0.0, std=gate_std)

        eff_init_m = max(seed_floor + 0.02, self.init_margin) if seed_floor > 0.0 else self.init_margin
        raw_m = encode_raw_margin(eff_init_m, seed_floor)
        self.erase_bias = nn.Parameter(torch.full((1, self.num_kv_heads, 1), float(init_beta_bias), dtype=torch.float32))
        self.write_bias = nn.Parameter(torch.full((1, self.num_kv_heads, 1), float(init_write_bias), dtype=torch.float32))
        self.raw_margin = nn.Parameter(torch.full((self.num_kv_heads,), raw_m, dtype=torch.float32))
        self.log_erase_scale = nn.Parameter(
            torch.full((1, self.num_kv_heads, 1), math.log(max(1e-6, float(init_erase_scale))), dtype=torch.float32)
        )
        if self.use_key_salience:
            self.salience_bias = nn.Parameter(torch.zeros((1, self.num_kv_heads, 1), dtype=torch.float32))
        else:
            self.register_parameter("salience_bias", None)
        self.think_end_beta_bonus = nn.Parameter(torch.zeros((1, self.num_kv_heads, 1), dtype=torch.float32))
        self.think_span_gamma_boost = nn.Parameter(torch.zeros((1, self.num_kv_heads, 1), dtype=torch.float32))

    def set_effective_min_margin(self, val: float) -> None:
        if self._eff_min_margin.device.type != "meta":
            with torch.no_grad():
                self._eff_min_margin.fill_(float(val))

    def set_adaptive_warmup(self, ramp: float, start_floor: float = 0.12) -> None:
        if self.has_adaptive_floor and self._warmup_blend.device.type != "meta":
            with torch.no_grad():
                self._warmup_blend.fill_(float(ramp))
                self._warmup_start.fill_(float(start_floor))

    def train(self, mode: bool = True) -> SphericalCapSidecar:
        self._eval_fused_proj_cache = None
        return super().train(mode)

    def reset_erase_projections(self, std: float = 0.02) -> None:
        self._eval_fused_proj_cache = None
        self.set_effective_min_margin(self.min_margin)
        if self.w_k_erase.weight.device.type == "meta":
            return
        if self.w_q_erase.bias is not None:
            nn.init.zeros_(self.w_q_erase.bias)
        if self.w_k_erase.bias is not None:
            nn.init.zeros_(self.w_k_erase.bias)
        rho = self.erase_qk_corr_init
        if self.stiefel_erase_proj:
            with torch.no_grad():
                dev = self.w_k_erase.weight.device
                dt = self.w_k_erase.weight.dtype
                shape_3d = (self.num_kv_heads, self.erase_dim, self.hidden_size)
                k_ortho = stiefel_polar_project(torch.randn(shape_3d, device=dev, dtype=torch.float32), iters=8)
                if rho <= 0.0:
                    q_ortho = stiefel_polar_project(torch.randn(shape_3d, device=dev, dtype=torch.float32), iters=8)
                elif rho >= 1.0:
                    q_ortho = k_ortho.clone()
                else:
                    noise = stiefel_polar_project(torch.randn(shape_3d, device=dev, dtype=torch.float32), iters=8)
                    noise = F.normalize(noise - (noise * k_ortho).sum(dim=-1, keepdim=True) * k_ortho, p=2.0, dim=-1, eps=1e-6)
                    q_init = rho * k_ortho + math.sqrt(max(0.0, 1.0 - rho * rho)) * noise
                    q_ortho = stiefel_polar_project(q_init, iters=8)
                self.w_k_erase.weight.copy_(k_ortho.reshape(-1, self.hidden_size).to(dtype=dt))
                self.w_q_erase.weight.copy_(q_ortho.reshape(-1, self.hidden_size).to(dtype=dt))
            return
        nn.init.normal_(self.w_k_erase.weight, mean=0.0, std=std)
        if rho <= 0.0:
            nn.init.normal_(self.w_q_erase.weight, mean=0.0, std=std)
        else:
            with torch.no_grad():
                noise = torch.empty_like(self.w_q_erase.weight).normal_(mean=0.0, std=std)
                self.w_q_erase.weight.copy_(rho * self.w_k_erase.weight + math.sqrt(max(0.0, 1.0 - rho * rho)) * noise)

    def kappa(self) -> torch.Tensor:
        if self.has_adaptive_floor:
            if not self.training:
                return decode_margin(self.raw_margin.float(), self.adaptive_min_margin.float())
            w = self._warmup_blend.float()
            s = self._warmup_start.float()
            eff_f = s + w * (self.adaptive_min_margin.float() - s)
            return decode_margin(self.raw_margin.float(), eff_f)
        if self.min_margin <= 0.0:
            return decode_margin(self.raw_margin.float(), 0.0)
        return decode_margin(self.raw_margin.float(), self._eff_min_margin.float())

    def _effective_erase_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.stiefel_erase_proj:
            return self.w_q_erase.weight.to(dtype), self.w_k_erase.weight.to(dtype)
        proj_dim = self.num_kv_heads * self.erase_dim
        wq_3d = self.w_q_erase.weight.view(self.num_kv_heads, self.erase_dim, self.hidden_size)
        wk_3d = self.w_k_erase.weight.view(self.num_kv_heads, self.erase_dim, self.hidden_size)
        q_ortho, k_ortho = stiefel_polar_project(torch.cat([wq_3d, wk_3d], dim=0), iters=5).chunk(2, dim=0)
        return q_ortho.reshape(proj_dim, self.hidden_size).to(dtype), k_ortho.reshape(proj_dim, self.hidden_size).to(dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        think_end_mask: torch.Tensor | None = None,
        in_think_mask: torch.Tensor | None = None,
        beta_multiplier: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        proj_dim = self.num_kv_heads * self.erase_dim
        x_proj = hidden_states.to(self.w_q_erase.weight.dtype)
        split_sizes = [proj_dim, proj_dim, self.num_kv_heads, self.num_kv_heads]
        if self.salience_gate is not None:
            split_sizes.append(self.num_kv_heads)

        use_eval_cache = not self.training and not torch.is_grad_enabled()
        wq_eff: torch.Tensor | None = None
        wk_eff: torch.Tensor | None = None
        wq_b_cached: torch.Tensor | None = None
        wk_b_cached: torch.Tensor | None = None
        kappa_cached: torch.Tensor | None = None
        if use_eval_cache:
            cache_key = (
                x_proj.device,
                x_proj.dtype,
                self.w_q_erase.weight.data_ptr(),
                self.w_q_erase.weight._version,
                None if self.w_q_erase.bias is None else self.w_q_erase.bias._version,
                self.w_k_erase.weight.data_ptr(),
                self.w_k_erase.weight._version,
                None if self.w_k_erase.bias is None else self.w_k_erase.bias._version,
                self.erase_gate.weight._version,
                self.write_gate.weight._version,
                None if self.salience_gate is None else self.salience_gate.weight._version,
                self.raw_margin._version,
                self.adaptive_min_margin._version if self.has_adaptive_floor else None,
                self._warmup_blend._version if self.has_adaptive_floor else None,
                self._eff_min_margin._version,
            )
            if self._eval_fused_proj_cache is not None and self._eval_fused_proj_cache[0] == cache_key:
                _, fused_w, wq_b_cached, wk_b_cached, kappa_cached = self._eval_fused_proj_cache
            else:
                wq_c, wk_c = self._effective_erase_weights(x_proj.dtype)
                parts = [wq_c, wk_c, self.erase_gate.weight.to(x_proj.dtype), self.write_gate.weight.to(x_proj.dtype)]
                if self.salience_gate is not None:
                    parts.append(self.salience_gate.weight.to(x_proj.dtype))
                fused_w = torch.cat(parts, dim=0).contiguous()
                wqb_tmp = _clamp_erase_bias(self.w_q_erase.bias, self.num_kv_heads, self.erase_dim, self.erase_bias_max_norm)
                wkb_tmp = _clamp_erase_bias(self.w_k_erase.bias, self.num_kv_heads, self.erase_dim, self.erase_bias_max_norm)
                wq_b_cached = None if wqb_tmp is None else wqb_tmp.detach().contiguous()
                wk_b_cached = None if wkb_tmp is None else wkb_tmp.detach().contiguous()
                kappa_cached = self.kappa().detach().contiguous()
                self._eval_fused_proj_cache = (cache_key, fused_w, wq_b_cached, wk_b_cached, kappa_cached)

            lin_out = F.linear(x_proj, fused_w)
            if can_use_triton_sidecar_post(lin_out, self.erase_dim):
                u_hat, raw_w, beta, gamma_tok = triton_sidecar_post_fwd(
                    lin_out=lin_out,
                    wq_b=wq_b_cached,
                    wk_b=wk_b_cached,
                    erase_bias=self.erase_bias,
                    write_bias=self.write_bias,
                    salience_bias=self.salience_bias,
                    log_erase_scale=self.log_erase_scale,
                    think_end_beta_bonus=self.think_end_beta_bonus,
                    think_span_gamma_boost=self.think_span_gamma_boost,
                    think_end_mask=think_end_mask,
                    in_think_mask=in_think_mask,
                    num_kv_heads=self.num_kv_heads,
                    erase_dim=self.erase_dim,
                    has_salience=self.salience_gate is not None,
                    use_think_carrier=self.use_think_carrier,
                    gamma_floor=self.gamma_floor,
                    beta_multiplier=beta_multiplier,
                )
                assert kappa_cached is not None
                return u_hat, raw_w, beta, gamma_tok, kappa_cached
            outs = lin_out.split(tuple(split_sizes), dim=-1)
        else:
            wq_eff, wk_eff = self._effective_erase_weights(x_proj.dtype)
            weight_parts = [wq_eff, wk_eff, self.erase_gate.weight.to(x_proj.dtype), self.write_gate.weight.to(x_proj.dtype)]
            if self.salience_gate is not None:
                weight_parts.append(self.salience_gate.weight.to(x_proj.dtype))
            fused_w = torch.cat(weight_parts, dim=0)
            outs = F.linear(x_proj, fused_w).split(tuple(split_sizes), dim=-1)

        u_lin, w_lin, b_lin, g_lin = outs[0], outs[1], outs[2], outs[3]
        s_lin = outs[4] if self.salience_gate is not None else None

        raw_u = u_lin.float()
        raw_w = w_lin.float()
        wq_b = wq_b_cached if use_eval_cache else _clamp_erase_bias(self.w_q_erase.bias, self.num_kv_heads, self.erase_dim, self.erase_bias_max_norm)
        wk_b = wk_b_cached if use_eval_cache else _clamp_erase_bias(self.w_k_erase.bias, self.num_kv_heads, self.erase_dim, self.erase_bias_max_norm)
        if wq_b is not None:
            raw_u = raw_u + wq_b
        if wk_b is not None:
            raw_w = raw_w + wk_b
        raw_u = raw_u.view(bsz, seq_len, self.num_kv_heads, self.erase_dim).transpose(1, 2)
        raw_w = raw_w.view(bsz, seq_len, self.num_kv_heads, self.erase_dim).transpose(1, 2)

        sal = None
        if s_lin is not None and self.salience_bias is not None:
            sal = F.softplus(s_lin.transpose(1, 2).float() + self.salience_bias.float())

        if self.use_think_carrier and self.erase_dim >= 4:
            u_c = raw_u[..., 1:]
            u_cn = u_c.norm(p=2.0, dim=-1, keepdim=True)
            u_perp = torch.where(u_cn > 1e-12, u_c / u_cn.clamp_min(1e-12), torch.zeros_like(u_c))

            w_c = raw_w[..., 1:]
            w_cn = w_c.norm(p=2.0, dim=-1, keepdim=True)
            w_perp = torch.where(w_cn > 1e-12, w_c / w_cn.clamp_min(1e-12), torch.zeros_like(w_c))

            if think_end_mask is not None:
                em = think_end_mask.unsqueeze(1).unsqueeze(-1).float()
                u0 = em.expand(bsz, self.num_kv_heads, seq_len, 1)
                u_hat = torch.cat([u0, (1.0 - em) * u_perp], dim=-1)
            else:
                u0 = u_perp.new_zeros((bsz, self.num_kv_heads, seq_len, 1))
                u_hat = torch.cat([u0, u_perp], dim=-1)

            if in_think_mask is not None:
                tm = in_think_mask.unsqueeze(1).unsqueeze(-1).float()
                span_alpha = torch.sigmoid(0.62 + self.think_span_gamma_boost.float()).unsqueeze(-1)
                w0 = (tm * span_alpha).expand(bsz, self.num_kv_heads, seq_len, 1)
                w_rest_scale = 1.0 - tm + tm * torch.sqrt((1.0 - span_alpha.square()).clamp_min(1e-8))
                w_dir = torch.cat([w0, w_rest_scale * w_perp], dim=-1)
            else:
                w0 = w_perp.new_zeros((bsz, self.num_kv_heads, seq_len, 1))
                w_dir = torch.cat([w0, w_perp], dim=-1)

            if sal is not None:
                raw_w = sal.unsqueeze(-1) * w_dir
            else:
                w_mag = raw_w.norm(p=2.0, dim=-1, keepdim=True).clamp_min(1e-6)
                raw_w = w_mag * w_dir

            beta_logit = b_lin.transpose(1, 2).float() + self.erase_bias.float()
            gamma_logit = g_lin.transpose(1, 2).float() + self.write_bias.float()
            if in_think_mask is not None:
                gamma_logit = gamma_logit + in_think_mask.unsqueeze(1).float() * (
                    1.0 + F.softplus(self.think_span_gamma_boost.float())
                )
            scale = self.log_erase_scale.float().exp().clamp(max=50.0)
            beta = (scale * F.softplus(beta_logit)) * float(beta_multiplier)
            if think_end_mask is not None:
                em_b = think_end_mask.unsqueeze(1).float()
                end_beta = (16.0 + scale * F.softplus(self.think_end_beta_bonus.float())) * float(beta_multiplier)
                beta = beta * (1.0 - em_b) + em_b * end_beta
        else:
            u_norm = raw_u.norm(p=2.0, dim=-1, keepdim=True)
            u_hat = torch.where(u_norm > 1e-12, raw_u / u_norm.clamp_min(1e-12), torch.zeros_like(raw_u))
            if sal is not None:
                w_norm = raw_w.norm(p=2.0, dim=-1, keepdim=True)
                w_dir = torch.where(w_norm > 1e-12, raw_w / w_norm.clamp_min(1e-12), torch.zeros_like(raw_w))
                raw_w = sal.unsqueeze(-1) * w_dir

            beta_logit = b_lin.transpose(1, 2).float() + self.erase_bias.float()
            if think_end_mask is not None:
                beta_logit = beta_logit + think_end_mask.unsqueeze(1).float() * F.softplus(
                    self.think_end_beta_bonus.float()
                )
            gamma_logit = g_lin.transpose(1, 2).float() + self.write_bias.float()
            if in_think_mask is not None:
                gamma_logit = gamma_logit + in_think_mask.unsqueeze(1).float() * F.softplus(
                    self.think_span_gamma_boost.float()
                )
            scale = self.log_erase_scale.float().exp().clamp(max=50.0)
            beta = (scale * F.softplus(beta_logit)) * float(beta_multiplier)

        gamma_tok = rectified_write_gate(gamma_logit, self.gamma_floor)
        return u_hat, raw_w, beta, gamma_tok, (kappa_cached if (use_eval_cache and kappa_cached is not None) else self.kappa())


class DeltaSoftmaxQwen35Attention(nn.Module):
    """Upgrades Qwen3_5Attention with SphericalCapSidecar, Partial Survival-Time RoPE,
    and tiled Constant-KV physical paged pool streaming."""

    def __init__(
        self,
        core_attn: Qwen3_5Attention,
        dsoft_cfg: Qwen35DeltaSoftmaxConfig,
        attach_lora: bool = False,
    ) -> None:
        super().__init__()
        self.core = core_attn
        self.cfg = dsoft_cfg
        self.layer_idx = core_attn.layer_idx
        self.head_dim = core_attn.head_dim
        self.num_q_heads = core_attn.config.num_attention_heads
        self.num_kv_heads = core_attn.config.num_key_value_heads
        self.num_kv_groups = core_attn.num_key_value_groups
        self.scaling = core_attn.scaling

        rope_params = core_attn.config.rope_parameters or {}
        rope_theta = float(rope_params.get("rope_theta", 10000000.0))
        partial_factor = float(rope_params.get("partial_rotary_factor", 0.25))
        self.rotary = PartialSurvivalRotaryEmbedding(
            head_dim=self.head_dim,
            partial_rotary_factor=partial_factor,
            rope_theta=rope_theta,
        )

        if attach_lora and dsoft_cfg.lora_r > 0:
            self.core.q_proj = LoRALinear(
                self.core.q_proj, r=dsoft_cfg.lora_r, alpha=dsoft_cfg.lora_alpha, dropout=dsoft_cfg.lora_dropout
            )
            self.core.o_proj = LoRALinear(
                self.core.o_proj, r=dsoft_cfg.lora_r, alpha=dsoft_cfg.lora_alpha, dropout=dsoft_cfg.lora_dropout
            )

        self.erase_kernel = SphericalCapSidecar(
            hidden_size=core_attn.config.hidden_size,
            num_kv_heads=self.num_kv_heads,
            erase_dim=dsoft_cfg.erase_dim,
            block_size=dsoft_cfg.block_size,
            init_margin=dsoft_cfg.init_margin,
            min_margin=dsoft_cfg.min_margin,
            adaptive_margin_quantile=dsoft_cfg.adaptive_margin_quantile,
            adaptive_margin_momentum=dsoft_cfg.adaptive_margin_momentum,
            adaptive_nonlocal_dist=dsoft_cfg.adaptive_nonlocal_dist,
            erase_qk_corr_init=dsoft_cfg.erase_qk_corr_init,
            stiefel_erase_proj=dsoft_cfg.stiefel_erase_proj,
            use_key_salience=dsoft_cfg.use_key_salience,
            gamma_floor=dsoft_cfg.gamma_floor,
            init_write_bias=dsoft_cfg.init_write_bias,
            init_erase_scale=dsoft_cfg.init_erase_scale,
            init_beta_bias=dsoft_cfg.init_beta_bias,
            zero_drift_weight=dsoft_cfg.zero_drift_weight,
            zd_chunk_size=dsoft_cfg.zd_chunk_size,
            erase_bias_max_norm=dsoft_cfg.erase_bias_max_norm,
            use_think_carrier=dsoft_cfg.use_think_carrier,
        )
        self._eval_qkv_cache: tuple[Any, ...] | None = None
        self._eval_o_cache: tuple[Any, ...] | None = None

    def train(self, mode: bool = True) -> DeltaSoftmaxQwen35Attention:
        self._eval_qkv_cache = None
        self._eval_o_cache = None
        return super().train(mode)

    def _apply_o_proj(self, x: torch.Tensor) -> torch.Tensor:
        op = self.core.o_proj
        if (
            not self.training
            and not torch.is_grad_enabled()
            and isinstance(op, LoRALinear)
            and isinstance(op.base_layer, nn.Linear)
        ):
            base = op.base_layer
            key = (
                x.device,
                x.dtype,
                base.weight.data_ptr(),
                base.weight._version,
                op.lora_a._version,
                op.lora_b._version,
                float(op.lora_scale),
            )
            if self._eval_o_cache is not None and self._eval_o_cache[0] == key:
                merged_w, merged_b = self._eval_o_cache[1], self._eval_o_cache[2]
            else:
                w = base.weight.detach().float()
                eff_s = op.scaling * float(op.lora_scale)
                if op.r > 0 and eff_s != 0.0:
                    w = w + (op.lora_b.detach().float() @ op.lora_a.detach().float()) * eff_s
                merged_w = w.to(device=x.device, dtype=x.dtype).contiguous()
                merged_b = None if base.bias is None else base.bias.detach().to(device=x.device, dtype=x.dtype)
                self._eval_o_cache = (key, merged_w, merged_b)
            return F.linear(x, merged_w, merged_b)
        return op(x)

    def _project_qkv_and_gate(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = hidden_states.shape
        qp, kp, vp = self.core.q_proj, self.core.k_proj, self.core.v_proj
        q_out_dim = self.num_q_heads * self.head_dim * 2
        kv_out_dim = self.num_kv_heads * self.head_dim

        qkv_fused_ok = False
        if not self.training and not torch.is_grad_enabled():
            if (
                isinstance(qp, nn.Linear)
                and isinstance(kp, nn.Linear)
                and isinstance(vp, nn.Linear)
                and qp.bias is None
                and kp.bias is None
                and vp.bias is None
                and qp.weight.dtype == hidden_states.dtype
                and kp.weight.dtype == hidden_states.dtype
                and vp.weight.dtype == hidden_states.dtype
            ):
                key = (
                    hidden_states.device,
                    hidden_states.dtype,
                    "linear3",
                    qp.weight.data_ptr(),
                    qp.weight._version,
                    kp.weight._version,
                    vp.weight._version,
                )
                if self._eval_qkv_cache is not None and self._eval_qkv_cache[0] == key:
                    fused_qkv_w = self._eval_qkv_cache[1]
                else:
                    rgs = (qp.weight.requires_grad, kp.weight.requires_grad, vp.weight.requires_grad)
                    fused_qkv_w = torch.cat([qp.weight.detach(), kp.weight.detach(), vp.weight.detach()], dim=0).contiguous()
                    qp.weight = nn.Parameter(fused_qkv_w[:q_out_dim], requires_grad=rgs[0])
                    kp.weight = nn.Parameter(fused_qkv_w[q_out_dim : q_out_dim + kv_out_dim], requires_grad=rgs[1])
                    vp.weight = nn.Parameter(fused_qkv_w[q_out_dim + kv_out_dim :], requires_grad=rgs[2])
                    new_key = (
                        hidden_states.device,
                        hidden_states.dtype,
                        "linear3",
                        qp.weight.data_ptr(),
                        qp.weight._version,
                        kp.weight._version,
                        vp.weight._version,
                    )
                    self._eval_qkv_cache = (new_key, fused_qkv_w)
                qkv_all = F.linear(hidden_states, fused_qkv_w)
                q_lin, k_lin, v_lin = torch.split(qkv_all, (q_out_dim, kv_out_dim, kv_out_dim), dim=-1)
                qkv_fused_ok = True
            elif (
                isinstance(qp, LoRALinear)
                and isinstance(qp.base_layer, nn.Linear)
                and isinstance(kp, nn.Linear)
                and isinstance(vp, nn.Linear)
                and qp.base_layer.bias is None
                and kp.bias is None
                and vp.bias is None
            ):
                q_base = qp.base_layer
                key = (
                    hidden_states.device,
                    hidden_states.dtype,
                    "lora_q",
                    q_base.weight.data_ptr(),
                    q_base.weight._version,
                    qp.lora_a._version,
                    qp.lora_b._version,
                    float(qp.lora_scale),
                    kp.weight._version,
                    vp.weight._version,
                )
                if self._eval_qkv_cache is not None and self._eval_qkv_cache[0] == key:
                    fused_qkv_w = self._eval_qkv_cache[1]
                else:
                    qw = q_base.weight.detach().float()
                    eff_qs = qp.scaling * float(qp.lora_scale)
                    if qp.r > 0 and eff_qs != 0.0:
                        qw = qw + (qp.lora_b.detach().float() @ qp.lora_a.detach().float()) * eff_qs
                    qw_dt = qw.to(device=hidden_states.device, dtype=hidden_states.dtype)
                    fused_qkv_w = torch.cat(
                        [
                            qw_dt,
                            kp.weight.detach().to(device=hidden_states.device, dtype=hidden_states.dtype),
                            vp.weight.detach().to(device=hidden_states.device, dtype=hidden_states.dtype),
                        ],
                        dim=0,
                    ).contiguous()
                    self._eval_qkv_cache = (key, fused_qkv_w)
                qkv_all = F.linear(hidden_states, fused_qkv_w)
                q_lin, k_lin, v_lin = torch.split(qkv_all, (q_out_dim, kv_out_dim, kv_out_dim), dim=-1)
                qkv_fused_ok = True

        if not qkv_fused_ok:
            q_lin = qp(hidden_states)
            k_lin = kp(hidden_states)
            v_lin = vp(hidden_states)

        q_and_gate = q_lin.view(bsz, seq_len, self.num_q_heads, self.head_dim * 2)
        q_raw, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate_flat = gate.reshape(bsz, seq_len, self.num_q_heads * self.head_dim)
        k_raw = k_lin.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        if can_use_triton_qk_rmsnorm(q_raw, k_raw):
            q, k = triton_qk_rmsnorm_1plw_transpose(
                q_raw, k_raw, self.core.q_norm.weight, self.core.k_norm.weight, self.core.q_norm.eps
            )
        elif (
            not self.training
            and HAS_MPS_SHADER
            and hidden_states.device.type == "mps"
            and hidden_states.dtype == torch.bfloat16
            and (self.head_dim % 4 == 0)
        ):
            q = metal_rmsnorm_1plw_bf16(q_raw, self.core.q_norm.weight, self.core.q_norm.eps).transpose(1, 2)
            k = metal_rmsnorm_1plw_bf16(k_raw, self.core.k_norm.weight, self.core.k_norm.eps).transpose(1, 2)
        else:
            q = self.core.q_norm(q_raw).transpose(1, 2)
            k = self.core.k_norm(k_raw).transpose(1, 2)
        v = v_lin.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v, gate_flat

    def _stream_inference_single_slot_projected(
        self,
        *,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        u_hat: torch.Tensor,
        w_raw: torch.Tensor,
        beta: torch.Tensor,
        gamma_tok: torch.Tensor,
        kappa: torch.Tensor,
        pool_view: StaticLayerPoolView,
        out_dtype: torch.dtype,
        gate_flat: torch.Tensor | None = None,
        force_sync_punch: bool = False,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        chunk_len = int(q.size(2))
        b_sz = pool_view.block_size
        n_hist_pages = pool_view.num_active_blocks
        slot_t = pool_view.active_slot_tensor()
        is_full_kv = self.cfg.eviction_policy == "full_kv"

        if can_use_triton_fused_1tok_decode(
            q=q,
            kv_dtype=pool_view.pool.kv_dtype,
            clock_mode=self.cfg.clock_mode,
            chunk_len=chunk_len,
            head_dim=self.head_dim,
            rotary_dim=self.rotary.rotary_dim,
            num_kv_groups=self.num_kv_groups,
            block_size=b_sz,
            erase_dim=self.cfg.erase_dim,
            attention_scaling=self.rotary.attention_scaling,
            gate_flat=gate_flat,
        ):
            assert gate_flat is not None
            inv_f = self.rotary.inv_freq
            if inv_f.device != q.device or inv_f.dtype != torch.float32 or not inv_f.is_contiguous():
                inv_f = inv_f.to(device=q.device, dtype=torch.float32).contiguous()
                self.rotary.inv_freq = inv_f
            t_len = pool_view.tail_len
            gated_out = triton_fused_1tok_ckv_decode(
                q=q,
                k_new=k_new,
                v_new=v_new,
                u_hat=u_hat,
                w_raw=w_raw,
                beta=beta,
                gamma_tok=gamma_tok,
                kappa=kappa,
                gate_flat=gate_flat,
                slot_t=slot_t,
                k_blocks=pool_view.pool.k_blocks,
                v_blocks=pool_view.pool.v_blocks,
                w_blocks=pool_view.pool.w_blocks,
                gamma_blocks=pool_view.pool.gamma_blocks,
                log_mass_blocks=pool_view.pool.log_mass_blocks,
                tail_k=pool_view.tail_k,
                tail_v=pool_view.tail_v,
                tail_w_raw=pool_view.tail_w_raw,
                tail_gamma=pool_view.tail_gamma,
                tail_len=t_len,
                inv_freq_f32=inv_f,
                clock_mode=self.cfg.clock_mode,
                scaling=self.scaling,
                num_kv_heads=self.num_kv_heads,
                num_kv_groups=self.num_kv_groups,
                block_size=b_sz,
                rotary_dim=self.rotary.rotary_dim,
                out_dtype=out_dtype,
                skip_erasure=is_full_kv,
            )
            comb_len = t_len + 1
            ev_m = 0
            ev_w = 0
            need_sync_punch = (comb_len == b_sz) or force_sync_punch
            if n_hist_pages > 0 and need_sync_punch and not is_full_kv:
                ev_m += pool_view.punch_dead_blocks_already_updated(slot_t=slot_t)
            if comb_len == b_sz:
                if is_full_kv:
                    w_p1 = q.new_zeros((self.num_kv_heads, self.cfg.erase_dim), dtype=torch.float32)
                    g_p1 = q.new_zeros((self.num_kv_heads,), dtype=torch.float32)
                else:
                    w_p1, g_p1 = triton_aggregate_single_tail_page(pool_view.tail_w_raw, pool_view.tail_gamma)
                em2, ew2 = pool_view.commit_closed_single_tail_block(w_p1, g_p1)
                ev_m += em2
                ev_w += ew2
                pool_view.tail_len = 0
            else:
                pool_view.tail_len = comb_len
            pool_view.total_seen_tokens += 1
            return gated_out, {
                "evicted_by_measure": ev_m,
                "evicted_by_watermark": ev_w,
                "active_tokens": pool_view.num_active_tokens,
            }
        if n_hist_pages > 0:
            if is_full_kv:
                hist_log_mass_start = q.new_zeros((n_hist_pages, self.num_kv_heads), dtype=torch.float32)
                cum_dmg_hist = q.new_zeros((1, self.num_kv_heads, chunk_len, n_hist_pages), dtype=torch.float32)
                hist_ell_traj = cum_dmg_hist
            elif can_use_triton_paged_step_damage_1tok(u_hat, chunk_len, n_hist_pages):
                hist_log_mass_start, cum_dmg_hist, hist_ell_traj = triton_paged_step_damage_1tok(
                    u_hat=u_hat,
                    beta=beta,
                    kappa=kappa,
                    slot_t=slot_t,
                    w_blocks=pool_view.pool.w_blocks,
                    gamma_blocks=pool_view.pool.gamma_blocks,
                    log_mass_blocks=pool_view.pool.log_mass_blocks,
                )
            else:
                hist_log_mass_start = pool_view.pool.log_mass_blocks.index_select(0, slot_t)
                w_hist = pool_view.pool.w_blocks.index_select(0, slot_t).permute(1, 0, 2).unsqueeze(0)
                g_hist = pool_view.pool.gamma_blocks.index_select(0, slot_t).transpose(0, 1).unsqueeze(0)
                dmg_hist = compute_spherical_cap_step_damage(u_hat, w_hist, beta, g_hist, kappa)
                cum_dmg_hist = dmg_hist if chunk_len == 1 else torch.cumsum(dmg_hist, dim=2)
                hist_ell_traj = hist_log_mass_start.transpose(0, 1).unsqueeze(0).unsqueeze(2) - cum_dmg_hist
        else:
            hist_log_mass_start = q.new_zeros((0, self.num_kv_heads), dtype=torch.float32)
            cum_dmg_hist = q.new_zeros((1, self.num_kv_heads, chunk_len, 0), dtype=torch.float32)
            hist_ell_traj = cum_dmg_hist

        pos_blocks, pos_tail, pos_query_kv = compute_streaming_positions(
            clock_mode=self.cfg.clock_mode,
            active_orig_pages=pool_view.active_orig_pages,
            active_log_mass=hist_log_mass_start,
            block_size=b_sz,
            tail_len=pool_view.tail_len,
            chunk_len=chunk_len,
            total_seen_before_chunk=pool_view.total_seen_tokens,
            batch_size=1,
            device=q.device,
        )
        pos_query_q = repeat_kv(pos_query_kv.unsqueeze(-1), self.num_kv_groups).squeeze(-1)
        q_rot = self.rotary.apply_partial_rope(q, pos_query_q)
        q_grp = q_rot.reshape(1, self.num_kv_heads, self.num_kv_groups * chunk_len, self.head_dim)

        use_mtl_kv_gather = (
            HAS_MPS_SHADER
            and q.device.type == "mps"
            and q.dtype == torch.bfloat16
            and pool_view.pool.kv_dtype == "bf16"
            and self.rotary.attention_scaling == 1.0
        )
        use_triton_kv_gather = can_use_triton_kv_gather(
            q=q,
            kv_dtype=pool_view.pool.kv_dtype,
            head_dim=self.head_dim,
            rotary_dim=self.rotary.rotary_dim,
            block_size=b_sz,
            attention_scaling=self.rotary.attention_scaling,
        )
        inv_freq_f32: torch.Tensor | None = None
        if (use_mtl_kv_gather or use_triton_kv_gather) and n_hist_pages > 0:
            inv_f = self.rotary.inv_freq
            if inv_f.device != q.device or inv_f.dtype != torch.float32 or not inv_f.is_contiguous():
                inv_f = inv_f.to(device=q.device, dtype=torch.float32).contiguous()
                self.rotary.inv_freq = inv_f
            inv_freq_f32 = inv_f

        use_mtl_paged_flash_decode = (
            use_mtl_kv_gather
            and chunk_len == 1
            and n_hist_pages > 0
            and self.head_dim == 256
            and self.rotary.rotary_dim == 64
            and self.num_kv_heads == 4
            and self.num_kv_groups == 4
            and b_sz == 16
        )
        use_triton_paged_flash_decode = can_use_triton_paged_flash_decode(
            q=q,
            kv_dtype=pool_view.pool.kv_dtype,
            chunk_len=chunk_len,
            n_hist_pages=n_hist_pages,
            head_dim=self.head_dim,
            rotary_dim=self.rotary.rotary_dim,
            num_kv_groups=self.num_kv_groups,
            block_size=b_sz,
            attention_scaling=self.rotary.attention_scaling,
        )

        if use_triton_paged_flash_decode:
            assert inv_freq_f32 is not None
            m_acc, l_acc, o_acc = triton_paged_ckv_flash_decode(
                q_rot=q_rot,
                k_blocks=pool_view.pool.k_blocks,
                v_blocks=pool_view.pool.v_blocks,
                slot_t=slot_t,
                pos_blocks=pos_blocks,
                hist_ell_traj=hist_ell_traj,
                inv_freq_f32=inv_freq_f32,
                scaling=self.scaling,
                num_kv_heads=self.num_kv_heads,
                num_kv_groups=self.num_kv_groups,
                block_size=b_sz,
                rotary_dim=self.rotary.rotary_dim,
            )
        elif use_mtl_paged_flash_decode:
            assert inv_freq_f32 is not None
            m_acc, l_acc, o_acc = metal_paged_ckv_flash_decode_d256(
                q_rot=q_rot,
                k_blocks=pool_view.pool.k_blocks,
                v_blocks=pool_view.pool.v_blocks,
                slot_t=slot_t,
                pos_blocks=pos_blocks,
                hist_ell_traj=hist_ell_traj,
                inv_freq_f32=inv_freq_f32,
                scaling=self.scaling,
            )
        else:
            m_acc = torch.full((1, self.num_q_heads, chunk_len, 1), float("-inf"), device=q.device, dtype=torch.float32)
            l_acc = torch.zeros((1, self.num_q_heads, chunk_len, 1), device=q.device, dtype=torch.float32)
            o_acc = torch.zeros((1, self.num_q_heads, chunk_len, self.head_dim), device=q.device, dtype=torch.float32)
            for tile_start in range(0, n_hist_pages, INFER_PAGE_TILE):
                tile_end = min(tile_start + INFER_PAGE_TILE, n_hist_pages)
                tile_slots = slot_t if (tile_start == 0 and tile_end == n_hist_pages) else slot_t[tile_start:tile_end]
                p_tile = tile_end - tile_start
                n_tok_tile = p_tile * b_sz
                pos_tile = pos_blocks[:, :, tile_start * b_sz : tile_end * b_sz]
                if use_triton_kv_gather:
                    assert inv_freq_f32 is not None
                    k_tile_rot, v_tile = triton_gather_partial_rope_kv(
                        pool_view.pool.k_blocks,
                        pool_view.pool.v_blocks,
                        tile_slots,
                        pos_tile,
                        inv_freq_f32,
                        self.rotary.rotary_dim,
                        q.dtype,
                    )
                elif use_mtl_kv_gather:
                    assert inv_freq_f32 is not None
                    k_tile_rot, v_tile = metal_gather_partial_rope_kv_bf16(
                        pool_view.pool.k_blocks,
                        pool_view.pool.v_blocks,
                        tile_slots,
                        pos_tile,
                        inv_freq_f32,
                        self.rotary.rotary_dim,
                    )
                else:
                    k_blk_raw, v_blk_raw = pool_view.pool.read_kv_slots(tile_slots, q.dtype)
                    k_tile = k_blk_raw.permute(1, 0, 2, 3).reshape(1, self.num_kv_heads, n_tok_tile, self.head_dim)
                    v_tile = v_blk_raw.permute(1, 0, 2, 3).reshape(1, self.num_kv_heads, n_tok_tile, self.head_dim)
                    k_tile_rot = self.rotary.apply_partial_rope(k_tile, pos_tile)

                raw_scores = torch.matmul(q_grp, k_tile_rot.transpose(-1, -2)).float() * self.scaling
                ell_tile = hist_ell_traj[:, :, :, tile_start:tile_end].repeat_interleave(b_sz, dim=-1).unsqueeze(2)
                scores_tile = (
                    raw_scores.view(1, self.num_kv_heads, self.num_kv_groups, chunk_len, n_tok_tile) + ell_tile
                ).view(1, self.num_q_heads, chunk_len, n_tok_tile)
                m_acc, l_acc, o_acc = _online_gqa_softmax_tile_step(
                    m_acc, l_acc, o_acc, scores_tile, v_tile, self.num_kv_heads, self.num_kv_groups
                )

        t_len = pool_view.tail_len
        if t_len > 0:
            k_comb = torch.cat([pool_view.tail_k[:, :t_len].unsqueeze(0).to(k_new.dtype), k_new], dim=2)
            v_comb = torch.cat([pool_view.tail_v[:, :t_len].unsqueeze(0).to(v_new.dtype), v_new], dim=2)
            w_comb = torch.cat([pool_view.tail_w_raw[:, :t_len].unsqueeze(0), w_raw], dim=2)
            g_comb = torch.cat([pool_view.tail_gamma[:, :t_len].unsqueeze(0), gamma_tok], dim=2)
            pos_comb = torch.cat([pos_tail, pos_query_kv], dim=-1)
        else:
            k_comb = k_new
            v_comb = v_new
            w_comb = w_raw
            g_comb = gamma_tok
            pos_comb = pos_query_kv

        comb_len = k_comb.size(2)
        n_new_pages = comb_len // b_sz
        if n_new_pages > 0:
            if is_full_kv:
                w_new_pages = q.new_zeros((1, self.num_kv_heads, n_new_pages, self.cfg.erase_dim), dtype=torch.float32)
                g_new_pages = q.new_zeros((1, self.num_kv_heads, n_new_pages), dtype=torch.float32)
                ell_comb = q.new_zeros((1, self.num_kv_heads, chunk_len, comb_len), dtype=torch.float32)
                final_new_log_mass = q.new_zeros((n_new_pages, self.num_kv_heads), dtype=torch.float32)
            else:
                w_new_pages, g_new_pages = aggregate_closed_pages(w_comb, g_comb, b_sz)
                if chunk_len == 1 and comb_len == b_sz:
                    # Single-token step just closed page 0 at the final index; no subsequent token in this chunk follows it.
                    ell_comb = q.new_zeros((1, self.num_kv_heads, 1, comb_len), dtype=torch.float32)
                    final_new_log_mass = q.new_zeros((1, self.num_kv_heads), dtype=torch.float32)
                else:
                    dmg_new = compute_spherical_cap_step_damage(u_hat, w_new_pages, beta, g_new_pages, kappa)
                    q_comb_idx = torch.arange(t_len, comb_len, device=q.device).view(chunk_len, 1)
                    close_comb_idx = ((torch.arange(n_new_pages, device=q.device) + 1) * b_sz - 1).view(1, n_new_pages)
                    after_close = (q_comb_idx > close_comb_idx).view(1, 1, chunk_len, n_new_pages).float()
                    ell_new_pages = -torch.cumsum(dmg_new * after_close, dim=2)
                    ell_closed_tok = ell_new_pages.repeat_interleave(b_sz, dim=-1)
                    rem = comb_len - n_new_pages * b_sz
                    if rem > 0:
                        ell_comb = torch.cat(
                            [ell_closed_tok, q.new_zeros((1, self.num_kv_heads, chunk_len, rem), dtype=torch.float32)], dim=-1
                        )
                    else:
                        ell_comb = ell_closed_tok
                    final_new_log_mass = ell_new_pages[:, :, -1, :].squeeze(0).transpose(0, 1).contiguous()
        else:
            w_new_pages = q.new_empty((1, self.num_kv_heads, 0, self.cfg.erase_dim), dtype=torch.float32)
            g_new_pages = q.new_empty((1, self.num_kv_heads, 0), dtype=torch.float32)
            ell_comb = q.new_zeros((1, self.num_kv_heads, chunk_len, comb_len), dtype=torch.float32)
            final_new_log_mass = q.new_empty((0, self.num_kv_heads), dtype=torch.float32)

        k_comb_rot = self.rotary.apply_partial_rope(k_comb, pos_comb)
        raw_local = torch.matmul(q_grp, k_comb_rot.transpose(-1, -2).contiguous()).float() * self.scaling
        if chunk_len == 1:
            scores_local = raw_local.view(1, self.num_q_heads, 1, comb_len)
        else:
            scores_local = (
                raw_local.view(1, self.num_kv_heads, self.num_kv_groups, chunk_len, comb_len) + ell_comb.unsqueeze(2)
            ).view(1, self.num_q_heads, chunk_len, comb_len)
            q_idx = torch.arange(t_len, comb_len, device=q.device).view(chunk_len, 1)
            k_idx = torch.arange(0, comb_len, device=q.device).view(1, comb_len)
            scores_local = scores_local.masked_fill((k_idx > q_idx).view(1, 1, chunk_len, comb_len), float("-inf"))
        m_acc, l_acc, o_acc = _online_gqa_softmax_tile_step(
            m_acc, l_acc, o_acc, scores_local, v_comb, self.num_kv_heads, self.num_kv_groups
        )

        attn_out = (o_acc / l_acc.clamp_min(1e-12)).to(out_dtype)
        attn_merged = attn_out.transpose(1, 2).contiguous().view(1, chunk_len, self.num_q_heads * self.head_dim)

        ev_m = 0
        ev_w = 0
        if n_hist_pages > 0:
            # On 1-token decode where no new page closes, defer host-syncing dead-slot reclaim until page boundary
            # (or immediate `</think>` closure) to avoid 8 mid-model GPU->CPU pipeline stalls/tok.
            need_sync_punch = chunk_len > 1 or n_new_pages > 0 or force_sync_punch
            ev_m += pool_view.apply_damage_and_punch(
                cum_dmg_hist[:, :, -1, :].squeeze(0),
                slot_t=slot_t,
                prev_log_mass=hist_log_mass_start,
                sync_evict=need_sync_punch,
            )

        if n_new_pages > 0:
            used = n_new_pages * b_sz
            k_closed = k_comb[0, :, :used, :].view(self.num_kv_heads, n_new_pages, b_sz, self.head_dim).permute(1, 0, 2, 3).contiguous()
            v_closed = v_comb[0, :, :used, :].view(self.num_kv_heads, n_new_pages, b_sz, self.head_dim).permute(1, 0, 2, 3).contiguous()
            em2, ew2 = pool_view.commit_closed_blocks(
                k_closed,
                v_closed,
                w_new_pages.squeeze(0).transpose(0, 1).contiguous(),
                g_new_pages.squeeze(0).transpose(0, 1).contiguous(),
                final_new_log_mass,
            )
            ev_m += em2
            ev_w += ew2

        new_tail_len = comb_len - n_new_pages * b_sz
        pool_view.tail_len = new_tail_len
        if new_tail_len > 0:
            s_tail = n_new_pages * b_sz
            pool_view.tail_k[:, :new_tail_len].copy_(k_comb[0, :, s_tail:, :].to(pool_view.tail_k.dtype))
            pool_view.tail_v[:, :new_tail_len].copy_(v_comb[0, :, s_tail:, :].to(pool_view.tail_v.dtype))
            pool_view.tail_w_raw[:, :new_tail_len].copy_(w_comb[0, :, s_tail:, :])
            pool_view.tail_gamma[:, :new_tail_len].copy_(g_comb[0, :, s_tail:])
        pool_view.total_seen_tokens += chunk_len

        if gate_flat is not None:
            attn_merged = attn_merged * torch.sigmoid(gate_flat)

        return attn_merged, {
            "evicted_by_measure": ev_m,
            "evicted_by_watermark": ev_w,
            "active_tokens": pool_view.num_active_tokens,
        }

    def forward_stream_inference(
        self,
        hidden_states: torch.Tensor,
        pool_view: StaticLayerPoolView,
        think_end_mask: torch.Tensor | None = None,
        in_think_mask: torch.Tensor | None = None,
        beta_multiplier: float = 1.0,
        force_sync_punch: bool = False,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        bsz, chunk_len, _ = hidden_states.shape
        if bsz != 1:
            raise ValueError("Pool-backed streaming inference expects batch_size == 1")
        q, k_new, v_new, gate_flat = self._project_qkv_and_gate(hidden_states)
        if self.cfg.eviction_policy in ("sliding_window", "full_kv"):
            u_hat = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len, self.cfg.erase_dim), dtype=torch.float32)
            w_raw = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len, self.cfg.erase_dim), dtype=torch.float32)
            beta = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len), dtype=torch.float32)
            gamma_tok = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len), dtype=torch.float32)
            kappa = self.erase_kernel.kappa()
        else:
            u_hat, w_raw, beta, gamma_tok, kappa = self.erase_kernel(
                hidden_states,
                think_end_mask=think_end_mask,
                in_think_mask=in_think_mask,
                beta_multiplier=beta_multiplier,
            )
        attn_gated, stats = self._stream_inference_single_slot_projected(
            q=q,
            k_new=k_new,
            v_new=v_new,
            u_hat=u_hat,
            w_raw=w_raw,
            beta=beta,
            gamma_tok=gamma_tok,
            kappa=kappa,
            pool_view=pool_view,
            out_dtype=hidden_states.dtype,
            gate_flat=gate_flat,
            force_sync_punch=force_sync_punch,
        )
        out = self._apply_o_proj(attn_gated)
        return out, stats

    def forward_batched_decode_1tok(
        self,
        hidden_states: torch.Tensor,
        pool_views: list[StaticLayerPoolView],
        think_end_mask: torch.Tensor | None = None,
        in_think_mask: torch.Tensor | None = None,
        beta_multiplier: float = 1.0,
        force_sync_punch_flags: list[bool] | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, int]]]:
        """Single-weight multi-slot batched 1-token decode across B independent Constant-KV pools."""
        bsz, chunk_len, _ = hidden_states.shape
        if chunk_len != 1 or len(pool_views) != bsz:
            raise ValueError(f"forward_batched_decode_1tok expects [B, 1, H] and len(pool_views)==B, got {hidden_states.shape} vs {len(pool_views)}")
        q, k_new, v_new, gate_flat = self._project_qkv_and_gate(hidden_states)
        if self.cfg.eviction_policy in ("sliding_window", "full_kv"):
            u_hat = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len, self.cfg.erase_dim), dtype=torch.float32)
            w_raw = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len, self.cfg.erase_dim), dtype=torch.float32)
            beta = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len), dtype=torch.float32)
            gamma_tok = hidden_states.new_zeros((bsz, self.num_kv_heads, chunk_len), dtype=torch.float32)
            kappa = self.erase_kernel.kappa()
        else:
            u_hat, w_raw, beta, gamma_tok, kappa = self.erase_kernel(
                hidden_states,
                think_end_mask=think_end_mask,
                in_think_mask=in_think_mask,
                beta_multiplier=beta_multiplier,
            )
        merged_list: list[torch.Tensor] = []
        stats_list: list[dict[str, int]] = []
        for b in range(bsz):
            m_b, st_b = self._stream_inference_single_slot_projected(
                q=q[b : b + 1],
                k_new=k_new[b : b + 1],
                v_new=v_new[b : b + 1],
                u_hat=u_hat[b : b + 1],
                w_raw=w_raw[b : b + 1],
                beta=beta[b : b + 1],
                gamma_tok=gamma_tok[b : b + 1],
                kappa=kappa,
                pool_view=pool_views[b],
                out_dtype=hidden_states.dtype,
                gate_flat=gate_flat[b : b + 1],
                force_sync_punch=bool(force_sync_punch_flags[b]) if force_sync_punch_flags is not None else False,
            )
            merged_list.append(m_b)
            stats_list.append(st_b)
        attn_gated = torch.cat(merged_list, dim=0) if bsz > 1 else merged_list[0]
        out = self._apply_o_proj(attn_gated)
        return out, stats_list
