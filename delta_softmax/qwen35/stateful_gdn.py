from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    apply_mask_to_padding_states,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

from delta_softmax.qwen35.kernels_metal import can_use_metal_gdn_step, metal_gdn_fused_recurrent_step, metal_int8_gemv_bf16
from delta_softmax.qwen35.kernels_triton import (
    can_use_triton_causal_conv1d_step,
    can_use_triton_gdn_fused_step,
    triton_causal_conv1d_silu_step,
    triton_gdn_conv1d_silu_gates_step,
)
from delta_softmax.qwen35.quant_loader import Int8WeightOnlyLinear

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule as fla_fused_recurrent_gated_delta_rule,
    )

    HAS_FLA_GDR = True
except Exception:
    fla_chunk_gated_delta_rule = None
    fla_fused_recurrent_gated_delta_rule = None
    HAS_FLA_GDR = False


@dataclass
class GDNLayerRunningState:
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    seen_tokens: int = 0

    def reset_inplace(self) -> None:
        self.conv_state.zero_()
        self.recurrent_state.zero_()
        self.seen_tokens = 0

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "conv_state": self.conv_state.detach().cpu(),
            "recurrent_state": self.recurrent_state.detach().cpu(),
            "seen_tokens": int(self.seen_tokens),
        }

    def load_snapshot_inplace(self, payload: dict[str, Any]) -> None:
        self.conv_state.copy_(payload["conv_state"].to(device=self.conv_state.device, dtype=self.conv_state.dtype))
        self.recurrent_state.copy_(
            payload["recurrent_state"].to(device=self.recurrent_state.device, dtype=self.recurrent_state.dtype)
        )
        self.seen_tokens = int(payload["seen_tokens"])


class StatefulGatedDeltaNetWrapper(nn.Module):
    """Wraps Qwen3_5GatedDeltaNet so multi-chunk streaming (seq_len > 1) preserves exact conv & recurrent states.

    Upstream HuggingFace Qwen3_5GatedDeltaNet only uses cached states when seq_len == 1, silently dropping
    recurrent_state & conv_state across chunk boundaries during chunked prefill. This wrapper fixes that
    with zero parameter name changes and pre-allocated constant-size inference state buffers.
    """

    def __init__(self, core: Qwen3_5GatedDeltaNet) -> None:
        super().__init__()
        if hasattr(core, "norm") and hasattr(core, "out_proj"):
            target_dev = core.out_proj.weight.device
            if target_dev.type != "meta":
                core.norm.to(device=target_dev)
        self.core = core
        self.layer_idx = core.layer_idx
        self.conv_dim = core.conv_dim
        self.conv_state_len = max(1, core.conv_kernel_size - 1)
        self.num_v_heads = core.num_v_heads
        self.head_k_dim = core.head_k_dim
        self.head_v_dim = core.head_v_dim
        self._metal_eval_cache: dict[str, Any] | None = None
        self._cuda_eval_cache: dict[str, Any] | None = None
        self._neg_a_exp_cache: tuple[tuple[Any, ...], torch.Tensor] | None = None

    def train(self, mode: bool = True) -> StatefulGatedDeltaNetWrapper:
        self._metal_eval_cache = None
        self._cuda_eval_cache = None
        self._neg_a_exp_cache = None
        return super().train(mode)

    def _prepare_cuda_eval_cache(self, dev: torch.device, dt: torch.dtype) -> dict[str, Any] | None:
        c = self.core
        projs = (c.in_proj_qkv, c.in_proj_z, c.in_proj_b, c.in_proj_a)
        if not all(isinstance(p, nn.Linear) and p.bias is None and p.weight.dtype == dt for p in projs):
            return None
        key = (
            dev,
            dt,
            projs[0].weight.data_ptr(),
            projs[0].weight._version,
            projs[1].weight._version,
            projs[2].weight._version,
            projs[3].weight._version,
            c.A_log._version,
            c.dt_bias._version,
        )
        if self._cuda_eval_cache is not None and self._cuda_eval_cache.get("key") == key:
            return self._cuda_eval_cache

        dims = [int(p.out_features) for p in projs]
        req_grads = [bool(p.weight.requires_grad) for p in projs]
        fused_w = torch.cat([p.weight.detach() for p in projs], dim=0).contiguous()
        off = 0
        for p, d_out, rg in zip(projs, dims, req_grads):
            p.weight = nn.Parameter(fused_w[off : off + d_out], requires_grad=rg)
            off += d_out

        new_key = (
            dev,
            dt,
            projs[0].weight.data_ptr(),
            projs[0].weight._version,
            projs[1].weight._version,
            projs[2].weight._version,
            projs[3].weight._version,
            c.A_log._version,
            c.dt_bias._version,
        )
        cache = {
            "key": new_key,
            "fused_w": fused_w,
            "dims": tuple(dims),
            "neg_a_exp": -c.A_log.detach().to(device=dev, dtype=torch.float32).exp().contiguous(),
            "dt_bias_f32": c.dt_bias.detach().to(device=dev, dtype=torch.float32).contiguous(),
        }
        self._cuda_eval_cache = cache
        return cache

    def _prepare_metal_cache(self, dev: torch.device) -> dict[str, Any]:
        c = self.core
        projs = (c.in_proj_qkv, c.in_proj_z, c.in_proj_b, c.in_proj_a)
        all_lin = all(isinstance(p, nn.Linear) and p.bias is None for p in projs)
        all_int8 = all(isinstance(p, Int8WeightOnlyLinear) and p.bias is None for p in projs)
        key = (
            dev,
            all_lin,
            all_int8,
            projs[0].weight.data_ptr() if all_lin else (projs[0].weight_q.data_ptr() if all_int8 else 0),
            c.conv1d.weight.data_ptr(),
        )
        if self._metal_eval_cache is not None and self._metal_eval_cache.get("key") == key:
            return self._metal_eval_cache

        cache: dict[str, Any] = {
            "key": key,
            "conv_w_2d": c.conv1d.weight.detach().to(device=dev, dtype=torch.bfloat16).squeeze(1).contiguous(),
            "conv_b": c.conv1d.bias.detach().to(device=dev, dtype=torch.bfloat16).contiguous() if c.conv1d.bias is not None else None,
            "conv_scratch": torch.empty(self.conv_dim, dtype=torch.float32, device=dev),
            "A_log_f32": c.A_log.detach().to(device=dev, dtype=torch.float32).contiguous(),
            "dt_bias_bf16": c.dt_bias.detach().to(device=dev, dtype=torch.bfloat16).contiguous(),
            "norm_w_bf16": c.norm.weight.detach().to(device=dev, dtype=torch.bfloat16).contiguous(),
            "mode": "separate",
        }
        if all_lin:
            cache["mode"] = "fused_bf16"
            cache["fused_w"] = torch.cat([p.weight.detach().to(device=dev, dtype=torch.bfloat16) for p in projs], dim=0).contiguous()
        elif all_int8:
            cache["mode"] = "fused_int8"
            cache["fused_wq"] = torch.cat([p.weight_q for p in projs], dim=0).contiguous()
            cache["fused_scale"] = torch.cat([p.scale.reshape(-1) for p in projs], dim=0).contiguous()
        self._metal_eval_cache = cache
        return cache

    def allocate_running_state(
        self,
        batch_size: int = 1,
        device: str | torch.device = "cpu",
        conv_dtype: torch.dtype = torch.bfloat16,
        recurrent_dtype: torch.dtype = torch.float32,
    ) -> GDNLayerRunningState:
        dev = torch.device(device)
        conv_st = torch.zeros((batch_size, self.conv_dim, self.conv_state_len), dtype=conv_dtype, device=dev)
        rec_st = torch.zeros(
            (batch_size, self.num_v_heads, self.head_k_dim, self.head_v_dim),
            dtype=recurrent_dtype,
            device=dev,
        )
        return GDNLayerRunningState(conv_state=conv_st, recurrent_state=rec_st, seen_tokens=0)

    def forward_chunk(
        self,
        hidden_states: torch.Tensor,
        running_state: GDNLayerRunningState | None = None,
        attention_mask: torch.Tensor | None = None,
        differentiable_state: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
        cu_seqlens: list[int] | tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        c = self.core
        if (
            not self.training
            and attention_mask is None
            and can_use_metal_gdn_step(hidden_states, self.head_k_dim, self.head_v_dim, running_state, differentiable_state)
        ):
            assert running_state is not None
            mc = self._prepare_metal_cache(hidden_states.device)
            val_dim = self.num_v_heads * self.head_v_dim
            if mc["mode"] == "fused_bf16":
                proj = F.linear(hidden_states, mc["fused_w"]).contiguous()
                z_buf = b_buf = a_buf = proj
                z_off, b_off, a_off = self.conv_dim, self.conv_dim + val_dim, self.conv_dim + val_dim + self.num_v_heads
            elif mc["mode"] == "fused_int8":
                proj = metal_int8_gemv_bf16(hidden_states, mc["fused_wq"], mc["fused_scale"])
                z_buf = b_buf = a_buf = proj
                z_off, b_off, a_off = self.conv_dim, self.conv_dim + val_dim, self.conv_dim + val_dim + self.num_v_heads
            else:
                proj = c.in_proj_qkv(hidden_states).contiguous()
                z_buf = c.in_proj_z(hidden_states).contiguous()
                b_buf = c.in_proj_b(hidden_states).contiguous()
                a_buf = c.in_proj_a(hidden_states).contiguous()
                z_off = b_off = a_off = 0

            gated_out = metal_gdn_fused_recurrent_step(
                proj_or_qkv=proj,
                z_in=z_buf,
                b_in=b_buf,
                a_in=a_buf,
                z_offset=z_off,
                b_offset=b_off,
                a_offset=a_off,
                conv_state=running_state.conv_state,
                conv_w_2d=mc["conv_w_2d"],
                conv_b=mc["conv_b"],
                conv_scratch=mc["conv_scratch"],
                A_log_f32=mc["A_log_f32"],
                dt_bias_bf16=mc["dt_bias_bf16"],
                norm_w_bf16=mc["norm_w_bf16"],
                recurrent_state=running_state.recurrent_state,
                conv_dim=self.conv_dim,
                state_len=self.conv_state_len,
                num_v_heads=self.num_v_heads,
                head_dim=self.head_v_dim,
                key_dim=c.key_dim,
                kv_rep=c.num_v_heads // c.num_k_heads,
                rms_eps=float(c.layer_norm_epsilon),
                seen_tokens=running_state.seen_tokens,
            )
            running_state.seen_tokens += 1
            return c.out_proj(gated_out), (running_state.conv_state, running_state.recurrent_state)

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        conv_w = c.conv1d.weight
        conv_b = c.conv1d.bias
        val_dim = self.num_v_heads * self.head_v_dim

        cuda_eval_cc = (
            self._prepare_cuda_eval_cache(hidden_states.device, hidden_states.dtype)
            if (
                not self.training
                and not torch.is_grad_enabled()
                and differentiable_state is None
                and attention_mask is None
                and hidden_states.is_cuda
            )
            else None
        )

        used_fused_step = False
        if cuda_eval_cc is not None:
            proj_all = F.linear(hidden_states, cuda_eval_cc["fused_w"])
            if (
                seq_len == 1
                and running_state is not None
                and can_use_triton_gdn_fused_step(
                    proj_all, running_state.conv_state, conv_w, self.conv_dim, self.num_v_heads
                )
            ):
                init_rec = running_state.recurrent_state if running_state.seen_tokens > 0 else None
                mixed_qkv, beta, g = triton_gdn_conv1d_silu_gates_step(
                    proj_all=proj_all,
                    conv_state=running_state.conv_state,
                    conv_w=conv_w,
                    conv_b=conv_b,
                    neg_a_exp=cuda_eval_cc["neg_a_exp"],
                    dt_bias=cuda_eval_cc["dt_bias_f32"],
                    conv_dim=self.conv_dim,
                    val_dim=val_dim,
                    num_v_heads=self.num_v_heads,
                    seen_tokens=running_state.seen_tokens,
                )
                z = proj_all[:, :, self.conv_dim : self.conv_dim + val_dim]
                used_fused_step = True
            else:
                qkv_proj, z_raw, b, a = torch.split(proj_all, cuda_eval_cc["dims"], dim=-1)
                z = z_raw.reshape(batch_size, seq_len, -1, c.head_v_dim)
        else:
            qkv_proj = c.in_proj_qkv(hidden_states)
            z = c.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, c.head_v_dim)
            b = c.in_proj_b(hidden_states)
            a = c.in_proj_a(hidden_states)

        if not used_fused_step:
            if (
                differentiable_state is None
                and running_state is not None
                and can_use_triton_causal_conv1d_step(qkv_proj, running_state.conv_state, conv_w)
            ):
                init_rec = running_state.recurrent_state if running_state.seen_tokens > 0 else None
                mixed_qkv = triton_causal_conv1d_silu_step(
                    qkv_1d=qkv_proj,
                    conv_state=running_state.conv_state,
                    conv_w=conv_w,
                    conv_b=conv_b,
                    seen_tokens=running_state.seen_tokens,
                )
            else:
                mixed_qkv = qkv_proj.transpose(1, 2)
                if differentiable_state is not None:
                    prev_conv, prev_rec = differentiable_state
                    if prev_conv is None:
                        prev_conv = mixed_qkv.new_zeros((batch_size, self.conv_dim, self.conv_state_len))
                    padded = torch.cat([prev_conv.to(mixed_qkv.dtype), mixed_qkv], dim=-1)
                    next_conv = padded[:, :, -self.conv_state_len:]
                    conv_out = F.conv1d(
                        padded.to(conv_w.dtype),
                        conv_w,
                        conv_b,
                        padding=0,
                        groups=self.conv_dim,
                    )
                    mixed_qkv = F.silu(conv_out[:, :, -seq_len:]).to(hidden_states.dtype)
                    init_rec = prev_rec
                elif running_state is not None:
                    if running_state.seen_tokens == 0:
                        running_state.conv_state.zero_()
                    padded = torch.cat([running_state.conv_state.to(mixed_qkv.dtype), mixed_qkv], dim=-1)
                    running_state.conv_state.copy_(padded[:, :, -self.conv_state_len:].to(running_state.conv_state.dtype))
                    conv_out = F.conv1d(
                        padded.to(conv_w.dtype),
                        conv_w,
                        conv_b,
                        padding=0,
                        groups=self.conv_dim,
                    )
                    mixed_qkv = F.silu(conv_out[:, :, -seq_len:]).to(hidden_states.dtype)
                    init_rec = running_state.recurrent_state if running_state.seen_tokens > 0 else None
                else:
                    if cu_seqlens is not None and len(cu_seqlens) > 2:
                        conv_pieces: list[torch.Tensor] = []
                        for seg_s, seg_e in zip(cu_seqlens[:-1], cu_seqlens[1:]):
                            if seg_e <= seg_s:
                                continue
                            seg_len = seg_e - seg_s
                            seg_qkv = mixed_qkv[:, :, seg_s:seg_e]
                            seg_zeros = seg_qkv.new_zeros((batch_size, self.conv_dim, self.conv_state_len))
                            seg_pad = torch.cat([seg_zeros, seg_qkv], dim=-1)
                            seg_conv = F.conv1d(
                                seg_pad.to(conv_w.dtype),
                                conv_w,
                                conv_b,
                                padding=0,
                                groups=self.conv_dim,
                            )
                            conv_pieces.append(F.silu(seg_conv[:, :, -seg_len:]).to(hidden_states.dtype))
                        next_conv = seg_pad[:, :, -self.conv_state_len:]
                        mixed_qkv = torch.cat(conv_pieces, dim=-1)
                        init_rec = None
                    else:
                        prev_zeros = mixed_qkv.new_zeros((batch_size, self.conv_dim, self.conv_state_len))
                        padded = torch.cat([prev_zeros, mixed_qkv], dim=-1)
                        next_conv = padded[:, :, -self.conv_state_len:]
                        conv_out = F.conv1d(
                            padded.to(conv_w.dtype),
                            conv_w,
                            conv_b,
                            padding=0,
                            groups=self.conv_dim,
                        )
                        mixed_qkv = F.silu(conv_out[:, :, -seq_len:]).to(hidden_states.dtype)
                        init_rec = None
                mixed_qkv = mixed_qkv.transpose(1, 2)

            beta = b.sigmoid()
            if cuda_eval_cc is not None:
                neg_a_exp = cuda_eval_cc["neg_a_exp"]
            elif not self.training and not torch.is_grad_enabled():
                a_key = (c.A_log.device, c.A_log.data_ptr(), c.A_log._version)
                if self._neg_a_exp_cache is not None and self._neg_a_exp_cache[0] == a_key:
                    neg_a_exp = self._neg_a_exp_cache[1]
                else:
                    neg_a_exp = -c.A_log.detach().float().exp()
                    self._neg_a_exp_cache = (a_key, neg_a_exp)
            else:
                neg_a_exp = -c.A_log.float().exp()
            g = neg_a_exp * F.softplus(a.float() + c.dt_bias)

        query, key, value = torch.split(mixed_qkv, [c.key_dim, c.key_dim, c.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, c.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, c.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, c.head_v_dim)

        use_direct_fla = bool(query.is_cuda and HAS_FLA_GDR)
        if not use_direct_fla and c.num_v_heads // c.num_k_heads > 1:
            rep = c.num_v_heads // c.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        if use_direct_fla:
            assert fla_fused_recurrent_gated_delta_rule is not None and fla_chunk_gated_delta_rule is not None
            rec_fn = fla_fused_recurrent_gated_delta_rule
            chunk_fn = fla_chunk_gated_delta_rule
        else:
            rec_fn = (
                getattr(c, "recurrent_gated_delta_rule", torch_recurrent_gated_delta_rule)
                if query.is_cuda
                else torch_recurrent_gated_delta_rule
            )
            chunk_fn = (
                getattr(c, "chunk_gated_delta_rule", torch_chunk_gated_delta_rule)
                if query.is_cuda
                else torch_chunk_gated_delta_rule
            )

        if seq_len == 1 and init_rec is not None:
            core_attn_out, last_rec = rec_fn(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=init_rec,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        elif (
            running_state is None
            and differentiable_state is None
            and cu_seqlens is not None
            and len(cu_seqlens) > 2
        ):
            out_pieces: list[torch.Tensor] = []
            last_rec = None
            for seg_s, seg_e in zip(cu_seqlens[:-1], cu_seqlens[1:]):
                if seg_e <= seg_s:
                    continue
                seg_out, last_rec = chunk_fn(
                    query[:, seg_s:seg_e],
                    key[:, seg_s:seg_e],
                    value[:, seg_s:seg_e],
                    g=g[:, seg_s:seg_e],
                    beta=beta[:, seg_s:seg_e],
                    initial_state=None,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=True,
                )
                out_pieces.append(seg_out)
            core_attn_out = torch.cat(out_pieces, dim=1)
        else:
            core_attn_out, last_rec = chunk_fn(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=init_rec,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )

        if running_state is not None and differentiable_state is None:
            if (
                last_rec.dtype == running_state.recurrent_state.dtype
                and last_rec.shape == running_state.recurrent_state.shape
                and running_state.recurrent_state._base is None
            ):
                running_state.recurrent_state = last_rec if last_rec.is_contiguous() else last_rec.contiguous()
            else:
                running_state.recurrent_state.copy_(last_rec.to(running_state.recurrent_state.dtype))
            running_state.seen_tokens += seq_len
            next_conv = running_state.conv_state

        core_attn_out = core_attn_out.reshape(-1, c.head_v_dim)
        z_flat = (z if z.is_contiguous() else z.contiguous()).reshape(-1, c.head_v_dim)
        if core_attn_out.is_cuda:
            normed_gated = c.norm(core_attn_out, z_flat)
        else:
            in_dt = core_attn_out.dtype
            hf = core_attn_out.float()
            var = hf.pow(2).mean(-1, keepdim=True)
            hf = hf * torch.rsqrt(var + c.layer_norm_epsilon)
            w_norm = c.norm.weight.to(device=core_attn_out.device, dtype=in_dt)
            normed_gated = (w_norm * hf.to(in_dt) * F.silu(z_flat.float())).to(in_dt)
        core_attn_out = normed_gated.reshape(batch_size, seq_len, -1)
        out = c.out_proj(core_attn_out)
        return out, (next_conv, last_rec)
