from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from delta_softmax.qwen35.config import Qwen35DeltaSoftmaxConfig
from delta_softmax.qwen35.attention import DeltaSoftmaxQwen35Attention
from delta_softmax.qwen35.kernels_metal import HAS_MPS_SHADER, metal_int8_swiglu_mlp_step, metal_rmsnorm_1plw_bf16
from delta_softmax.qwen35.kernels_triton import (
    HAS_TRITON,
    can_use_triton_rmsnorm,
    triton_fused_add_rmsnorm_1plw,
    triton_rmsnorm_1plw,
    triton_silu_and_mul,
)
from delta_softmax.qwen35.quant_loader import (
    Int8WeightOnlyLinear,
    LoRALinear,
    iter_pure_text_safetensor_tensors,
    quantize_backbone_linears_inplace,
)
from delta_softmax.qwen35.stateful_gdn import GDNLayerRunningState, StatefulGatedDeltaNetWrapper
from delta_softmax.qwen35.static_pool import (
    SharedPhysicalBlockPool,
    StaticLayerPoolView,
    load_hybrid_dmem,
    save_hybrid_dmem,
)


def compute_think_masks(
    input_ids: torch.Tensor,
    think_start_id: int | None,
    think_end_id: int | None,
    initial_in_think: bool = False,
    cpu_ids_1d: list[int] | None = None,
    cu_seqlens: list[int] | tuple[int, ...] | None = None,
    think_erase_id: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
    er_id_opt = think_erase_id if think_erase_id is not None else think_end_id
    if er_id_opt is None:
        return None, None, initial_in_think
    s_id = None if think_start_id is None else int(think_start_id)
    e_id = None if think_end_id is None else int(think_end_id)
    er_id = int(er_id_opt)
    reset_positions: set[int] = (
        {int(x) for x in cu_seqlens[1:-1] if int(x) > 0}
        if (cu_seqlens is not None and len(cu_seqlens) > 2)
        else set()
    )
    if cpu_ids_1d is not None and input_ids.size(0) == 1:
        cur = initial_in_think
        row: list[bool] = []
        has_end = False
        has_in = False
        for t_idx, tok in enumerate(cpu_ids_1d):
            if t_idx in reset_positions:
                cur = initial_in_think
            if s_id is not None and tok == s_id:
                cur = True
            if tok == er_id:
                has_end = True
                cur = False
            elif e_id is not None and tok == e_id:
                cur = False
            if s_id is not None:
                row.append(cur)
                has_in = has_in or cur
        end_m = (input_ids == er_id) if has_end else None
        if s_id is None:
            return end_m, None, initial_in_think
        in_m = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if (len(cpu_ids_1d) == 1 and row[0])
            else (torch.tensor([row], dtype=torch.bool, device=input_ids.device) if has_in else None)
        )
        return end_m, in_m, cur
    end_mask = input_ids == er_id
    if s_id is None:
        return end_mask, None, initial_in_think

    bsz, _ = input_ids.shape
    final_state = initial_in_think
    ids_cpu = input_ids.detach().cpu().tolist()
    in_think_cpu: list[list[bool]] = []
    for b in range(bsz):
        cur = initial_in_think
        row = []
        for t_idx, tok in enumerate(ids_cpu[b]):
            if t_idx in reset_positions:
                cur = initial_in_think
            if tok == s_id:
                cur = True
            elif tok == er_id or (e_id is not None and tok == e_id):
                cur = False
            row.append(cur)
        in_think_cpu.append(row)
        if b == 0:
            final_state = cur
    in_think = torch.tensor(in_think_cpu, dtype=torch.bool, device=input_ids.device)
    return end_mask, in_think, final_state



def normalize_cu_seqlens(
    cu_seqlens: list[int] | tuple[int, ...] | torch.Tensor | None,
    seq_len: int,
    block_size: int = 16,
) -> list[int] | None:
    """Normalize optional packed-document cumulative lengths into strictly increasing page-aligned `[0, ..., seq_len]`."""
    if cu_seqlens is None:
        return None
    if isinstance(cu_seqlens, torch.Tensor):
        flat = [int(x) for x in cu_seqlens.detach().cpu().reshape(-1).tolist() if int(x) >= 0]
    else:
        flat = [int(x) for x in cu_seqlens if int(x) >= 0]
    interior = sorted({x for x in flat if 0 < x < seq_len and (block_size <= 1 or x % block_size == 0)})
    if not interior:
        return [0, int(seq_len)]
    return [0, *interior, int(seq_len)]



@dataclass
class DeltaSoftmaxDecodeSlot:
    slot_id: int
    shared_pool: SharedPhysicalBlockPool
    pool_views: dict[int, StaticLayerPoolView]
    in_think: bool = False
    seen_tokens: int = 0


@dataclass
class DeltaSoftmaxSlotBank:
    num_slots: int
    slots: list[DeltaSoftmaxDecodeSlot]
    gdn_bank: dict[int, GDNLayerRunningState]
    device: torch.device
    compute_dtype: torch.dtype


class Qwen35DeltaSoftmaxForCausalLM(nn.Module):
    """Qwen3.5 Hybrid (24 GDN + 8 Constant-KV Full-Attention) Constant-Memory Causal LM."""

    def __init__(
        self,
        cfg: Qwen35DeltaSoftmaxConfig,
        hf_causal_lm: Qwen3_5ForCausalLM | None = None,
        attach_lora: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hf_config = cfg.build_hf_text_config()
        self.backbone = hf_causal_lm if hf_causal_lm is not None else Qwen3_5ForCausalLM(self.hf_config)

        self.gdn_wrappers: dict[int, StatefulGatedDeltaNetWrapper] = {}
        self.ckv_attns: dict[int, DeltaSoftmaxQwen35Attention] = {}

        for idx, layer in enumerate(self.backbone.model.layers):
            l_type = self.hf_config.layer_types[idx]
            if l_type == "linear_attention":
                wrapper = StatefulGatedDeltaNetWrapper(layer.linear_attn)
                self.gdn_wrappers[idx] = wrapper
            else:
                ckv_attn = DeltaSoftmaxQwen35Attention(layer.self_attn, cfg, attach_lora=attach_lora)
                layer.self_attn = ckv_attn
                self.ckv_attns[idx] = ckv_attn

        self.shared_pool: SharedPhysicalBlockPool | None = None
        self.pool_views: dict[int, StaticLayerPoolView] = {}
        self.gdn_states: dict[int, GDNLayerRunningState] = {}
        self._in_think_stream_state: bool = False
        self._mlp_gate_up_cache: dict[int, tuple[Any, torch.Tensor]] = {}

    def train(self, mode: bool = True) -> Qwen35DeltaSoftmaxForCausalLM:
        self._mlp_gate_up_cache.clear()
        return super().train(mode)

    def _forward_mlp_fast(
        self,
        layer_idx: int,
        mlp: nn.Module,
        x: torch.Tensor,
        *,
        use_triton_fast: bool,
        is_mtl_decode_1: bool,
    ) -> torch.Tensor:
        if is_mtl_decode_1 and isinstance(mlp.gate_proj, Int8WeightOnlyLinear) and isinstance(mlp.up_proj, Int8WeightOnlyLinear):
            return metal_int8_swiglu_mlp_step(x, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        if (
            use_triton_fast
            and not self.training
            and getattr(self.hf_config, "hidden_act", "silu") == "silu"
            and isinstance(mlp.gate_proj, nn.Linear)
            and isinstance(mlp.up_proj, nn.Linear)
            and mlp.gate_proj.bias is None
            and mlp.up_proj.bias is None
            and mlp.gate_proj.weight.dtype == x.dtype
            and mlp.up_proj.weight.dtype == x.dtype
        ):
            gp, up = mlp.gate_proj, mlp.up_proj
            key = (x.device, x.dtype, gp.weight.data_ptr(), gp.weight._version, up.weight._version)
            cached = self._mlp_gate_up_cache.get(layer_idx)
            if cached is not None and cached[0] == key:
                gu_w = cached[1]
            else:
                inter = int(gp.out_features)
                rgs = (gp.weight.requires_grad, up.weight.requires_grad)
                gu_w = torch.cat([gp.weight.detach(), up.weight.detach()], dim=0).contiguous()
                gp.weight = nn.Parameter(gu_w[:inter], requires_grad=rgs[0])
                up.weight = nn.Parameter(gu_w[inter:], requires_grad=rgs[1])
                new_key = (x.device, x.dtype, gp.weight.data_ptr(), gp.weight._version, up.weight._version)
                self._mlp_gate_up_cache[layer_idx] = (new_key, gu_w)
            act = triton_silu_and_mul(F.linear(x, gu_w))
            return mlp.down_proj(act)
        return mlp(x)

    def init_static_runtime(self, device: str | torch.device | None = None, compute_dtype: torch.dtype | None = None) -> None:
        ref_param = next(self.backbone.parameters())
        dev = torch.device(device) if device is not None else ref_param.device
        dt = compute_dtype if compute_dtype is not None else (
            ref_param.dtype if ref_param.is_floating_point() else torch.bfloat16
        )

        cap_blocks = self.cfg.compute_pool_capacity_blocks()
        self.shared_pool = SharedPhysicalBlockPool(
            capacity=cap_blocks,
            num_kv_heads=self.hf_config.num_key_value_heads,
            block_size=self.cfg.block_size,
            head_dim=self.hf_config.head_dim,
            erase_dim=self.cfg.erase_dim,
            kv_dtype=self.cfg.kv_dtype,
            compute_dtype=dt,
            device=dev,
            unlimited=self.cfg.is_unlimited_pool,
            eviction_policy=self.cfg.eviction_policy,
        )
        self.pool_views.clear()
        for l_idx in sorted(self.ckv_attns.keys()):
            self.pool_views[l_idx] = StaticLayerPoolView(
                shared_pool=self.shared_pool,
                layer_idx=l_idx,
                evict_eps=self.cfg.evict_eps,
                sink_blocks=self.cfg.sink_blocks,
                recent_blocks=self.cfg.recent_blocks,
            )

        self.gdn_states.clear()
        for l_idx, g_wrap in self.gdn_wrappers.items():
            self.gdn_states[l_idx] = g_wrap.allocate_running_state(
                batch_size=1,
                device=dev,
                conv_dtype=dt,
                recurrent_dtype=torch.float32,
            )
        self._in_think_stream_state = False

    def reset_stream_state(self) -> None:
        if self.shared_pool is None:
            self.init_static_runtime()
            return
        for pv in self.pool_views.values():
            pv.reset()
        self.shared_pool.reset()
        for gs in self.gdn_states.values():
            gs.reset_inplace()
        self._in_think_stream_state = False

    def set_lora_scale(self, scale: float) -> None:
        s = float(scale)
        for ckv in self.ckv_attns.values():
            if isinstance(ckv.core.q_proj, LoRALinear):
                ckv.core.q_proj.lora_scale = s
            if isinstance(ckv.core.o_proj, LoRALinear):
                ckv.core.o_proj.lora_scale = s
            ckv._eval_qkv_cache = None
            ckv._eval_o_cache = None

    @torch.no_grad()
    def reset_lora_weights(self) -> None:
        """Reset `Q/O LoRA` back to exact zero-delta identity (`lora_b = 0`) while keeping trained `erase_kernel`."""
        for ckv in self.ckv_attns.values():
            if isinstance(ckv.core.q_proj, LoRALinear):
                ckv.core.q_proj.reset_lora_parameters()
            if isinstance(ckv.core.o_proj, LoRALinear):
                ckv.core.o_proj.reset_lora_parameters()
            ckv._eval_qkv_cache = None
            ckv._eval_o_cache = None

    @torch.no_grad()
    def merge_lora_and_quantize(
        self,
        quant_mode: str | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device | None = None,
    ) -> int:
        q_mode = quant_mode if quant_mode is not None else self.cfg.quant_mode
        for ckv in self.ckv_attns.values():
            if isinstance(ckv.core.q_proj, LoRALinear):
                ckv.core.q_proj = ckv.core.q_proj.merge_into_linear(dtype=compute_dtype)
            if isinstance(ckv.core.o_proj, LoRALinear):
                ckv.core.o_proj = ckv.core.o_proj.merge_into_linear(dtype=compute_dtype)
        return quantize_backbone_linears_inplace(
            self.backbone.model,
            quant_mode=q_mode,
            compute_dtype=compute_dtype,
            int4_group_size=self.cfg.int4_group_size,
            device=device,
        )

    @torch.no_grad()
    def forward_stream_chunk(
        self,
        input_ids: torch.Tensor,
        beta_multiplier: float = 1.0,
        logits_to_keep: int = 1,
        cpu_ids_1d: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        if self.shared_pool is None:
            self.init_static_runtime(device=input_ids.device)
        assert self.shared_pool is not None

        if self.cfg.enable_think_auto_erase:
            end_mask, in_think_mask, self._in_think_stream_state = compute_think_masks(
                input_ids,
                self.cfg.think_start_token_id,
                self.cfg.think_end_token_id,
                initial_in_think=self._in_think_stream_state,
                cpu_ids_1d=cpu_ids_1d,
                think_erase_id=self.cfg.effective_think_erase_token_id,
            )
            force_sync_punch = end_mask is not None and (cpu_ids_1d is not None or bool(end_mask.any()))
        else:
            end_mask, in_think_mask = None, None
            force_sync_punch = False

        hidden = self.backbone.model.embed_tokens(input_ids)
        use_triton_fast = can_use_triton_rmsnorm(hidden)
        use_mtl_fast = (
            not use_triton_fast
            and HAS_MPS_SHADER
            and hidden.device.type == "mps"
            and hidden.dtype == torch.bfloat16
            and (hidden.size(-1) % 4 == 0)
        )
        is_decode_1 = use_mtl_fast and hidden.shape[:2] == (1, 1)
        ev_m_total = 0
        ev_w_total = 0
        max_active_tok = 0

        layers = self.backbone.model.layers
        n_layers = len(layers)
        final_norm = self.backbone.model.norm

        if use_triton_fast and n_layers > 0:
            normed = triton_rmsnorm_1plw(hidden, layers[0].input_layernorm.weight, layers[0].input_layernorm.eps)
            for idx in range(n_layers):
                layer = layers[idx]
                if self.hf_config.layer_types[idx] == "linear_attention":
                    attn_out, _ = self.gdn_wrappers[idx].forward_chunk(
                        normed, running_state=self.gdn_states[idx]
                    )
                else:
                    attn_out, st = self.ckv_attns[idx].forward_stream_inference(
                        normed,
                        pool_view=self.pool_views[idx],
                        think_end_mask=end_mask,
                        in_think_mask=in_think_mask,
                        beta_multiplier=beta_multiplier,
                        force_sync_punch=force_sync_punch,
                    )
                    ev_m_total += st["evicted_by_measure"]
                    ev_w_total += st["evicted_by_watermark"]
                    max_active_tok = max(max_active_tok, st["active_tokens"])

                hidden, post_norm = triton_fused_add_rmsnorm_1plw(
                    hidden, attn_out, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps
                )
                mlp_out = self._forward_mlp_fast(
                    idx, layer.mlp, post_norm, use_triton_fast=True, is_mtl_decode_1=False
                )
                if idx + 1 < n_layers:
                    nxt_ln = layers[idx + 1].input_layernorm
                    hidden, normed = triton_fused_add_rmsnorm_1plw(hidden, mlp_out, nxt_ln.weight, nxt_ln.eps)
                else:
                    hidden, normed_final = triton_fused_add_rmsnorm_1plw(
                        hidden, mlp_out, final_norm.weight, final_norm.eps
                    )
            hidden = normed_final
        else:
            for idx, layer in enumerate(layers):
                residual = hidden
                normed = (
                    metal_rmsnorm_1plw_bf16(hidden, layer.input_layernorm.weight, layer.input_layernorm.eps)
                    if use_mtl_fast
                    else layer.input_layernorm(hidden)
                )
                if self.hf_config.layer_types[idx] == "linear_attention":
                    attn_out, _ = self.gdn_wrappers[idx].forward_chunk(
                        normed, running_state=self.gdn_states[idx]
                    )
                else:
                    attn_out, st = self.ckv_attns[idx].forward_stream_inference(
                        normed,
                        pool_view=self.pool_views[idx],
                        think_end_mask=end_mask,
                        in_think_mask=in_think_mask,
                        beta_multiplier=beta_multiplier,
                        force_sync_punch=force_sync_punch,
                    )
                    ev_m_total += st["evicted_by_measure"]
                    ev_w_total += st["evicted_by_watermark"]
                    max_active_tok = max(max_active_tok, st["active_tokens"])
                hidden = residual + attn_out
                residual = hidden
                post_norm = (
                    metal_rmsnorm_1plw_bf16(hidden, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps)
                    if use_mtl_fast
                    else layer.post_attention_layernorm(hidden)
                )
                mlp_out = self._forward_mlp_fast(
                    idx, layer.mlp, post_norm, use_triton_fast=False, is_mtl_decode_1=is_decode_1
                )
                hidden = residual + mlp_out

            hidden = (
                metal_rmsnorm_1plw_bf16(hidden, final_norm.weight, final_norm.eps)
                if use_mtl_fast
                else final_norm(hidden)
            )
        sliced = hidden[:, -logits_to_keep:, :] if logits_to_keep > 0 else hidden
        logits = self.backbone.lm_head(sliced)
        return logits, {
            "evicted_by_measure": ev_m_total,
            "evicted_by_watermark": ev_w_total,
            "max_layer_active_tokens": max_active_tok,
            "pool_allocated_blocks": self.shared_pool.num_allocated,
            "pool_free_blocks": self.shared_pool.num_free,
        }

    def init_batched_slot_bank(
        self,
        num_slots: int,
        device: str | torch.device | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> DeltaSoftmaxSlotBank:
        """Allocate `num_slots` independent Constant-KV pools + a batched `[num_slots, ...]` GDN state bank
        sharing a single backbone weight copy on one GPU."""
        if num_slots <= 0:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        ref_param = next(self.backbone.parameters())
        dev = torch.device(device) if device is not None else ref_param.device
        dt = compute_dtype if compute_dtype is not None else (
            ref_param.dtype if ref_param.is_floating_point() else torch.bfloat16
        )
        cap_blocks = self.cfg.compute_pool_capacity_blocks()
        attn_layer_ids = sorted(self.ckv_attns.keys())
        slots: list[DeltaSoftmaxDecodeSlot] = []
        for s_idx in range(num_slots):
            pool = SharedPhysicalBlockPool(
                capacity=cap_blocks,
                num_kv_heads=self.hf_config.num_key_value_heads,
                block_size=self.cfg.block_size,
                head_dim=self.hf_config.head_dim,
                erase_dim=self.cfg.erase_dim,
                kv_dtype=self.cfg.kv_dtype,
                compute_dtype=dt,
                device=dev,
                unlimited=self.cfg.is_unlimited_pool,
                eviction_policy=self.cfg.eviction_policy,
            )
            pvs: dict[int, StaticLayerPoolView] = {}
            for l_idx in attn_layer_ids:
                pvs[l_idx] = StaticLayerPoolView(
                    shared_pool=pool,
                    layer_idx=l_idx,
                    evict_eps=self.cfg.evict_eps,
                    sink_blocks=self.cfg.sink_blocks,
                    recent_blocks=self.cfg.recent_blocks,
                )
            slots.append(DeltaSoftmaxDecodeSlot(slot_id=s_idx, shared_pool=pool, pool_views=pvs))

        gdn_bank: dict[int, GDNLayerRunningState] = {}
        for l_idx, g_wrap in self.gdn_wrappers.items():
            gdn_bank[l_idx] = g_wrap.allocate_running_state(
                batch_size=num_slots,
                device=dev,
                conv_dtype=dt,
                recurrent_dtype=torch.float32,
            )
        return DeltaSoftmaxSlotBank(
            num_slots=num_slots,
            slots=slots,
            gdn_bank=gdn_bank,
            device=dev,
            compute_dtype=dt,
        )

    def reset_batched_slot(
        self,
        bank: DeltaSoftmaxSlotBank,
        slot_id: int,
        *,
        default_sink_blocks: int | None = None,
    ) -> None:
        slot = bank.slots[slot_id]
        for pv in slot.pool_views.values():
            if default_sink_blocks is not None:
                pv.sink_blocks = int(default_sink_blocks)
            pv.reset()
        slot.shared_pool.reset()
        slot.in_think = False
        slot.seen_tokens = 0
        for gst in bank.gdn_bank.values():
            gst.conv_state[slot_id].zero_()
            gst.recurrent_state[slot_id].zero_()

    @torch.no_grad()
    def forward_slot_chunk(
        self,
        bank: DeltaSoftmaxSlotBank,
        slot_id: int,
        input_ids: torch.Tensor,
        beta_multiplier: float = 1.0,
        logits_to_keep: int = 1,
        cpu_ids_1d: list[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Run a multi-token prefill/closure chunk directly into `bank.slots[slot_id]` with zero state copying."""
        slot = bank.slots[slot_id]
        prev_pool = self.shared_pool
        prev_views = self.pool_views
        prev_gdn = self.gdn_states
        prev_think = self._in_think_stream_state
        slot_gdn = {
            l_idx: GDNLayerRunningState(
                conv_state=gst.conv_state[slot_id : slot_id + 1],
                recurrent_state=gst.recurrent_state[slot_id : slot_id + 1],
                seen_tokens=slot.seen_tokens,
            )
            for l_idx, gst in bank.gdn_bank.items()
        }
        try:
            self.shared_pool = slot.shared_pool
            self.pool_views = slot.pool_views
            self.gdn_states = slot_gdn
            self._in_think_stream_state = slot.in_think
            logits, st = self.forward_stream_chunk(
                input_ids,
                beta_multiplier=beta_multiplier,
                logits_to_keep=logits_to_keep,
                cpu_ids_1d=cpu_ids_1d,
            )
            slot.in_think = self._in_think_stream_state
            slot.seen_tokens += int(input_ids.size(1))
            return logits, st
        finally:
            self.shared_pool = prev_pool
            self.pool_views = prev_views
            self.gdn_states = prev_gdn
            self._in_think_stream_state = prev_think

    @torch.no_grad()
    def forward_batched_decode_step(
        self,
        bank: DeltaSoftmaxSlotBank,
        slot_ids: list[int],
        input_ids: torch.Tensor,
        cpu_tids: list[int] | None = None,
        beta_multiplier: float = 1.0,
    ) -> tuple[torch.Tensor, list[dict[str, int]]]:
        """Step B active request slots by 1 token simultaneously with ONE shared 9B weight pass."""
        bsz = len(slot_ids)
        if bsz == 0 or input_ids.shape != (bsz, 1):
            raise ValueError(f"Expected input_ids shape ({bsz}, 1), got {input_ids.shape}")
        if bsz == 1:
            sid0 = slot_ids[0]
            c1 = [cpu_tids[0]] if cpu_tids is not None else None
            lg0, st0 = self.forward_slot_chunk(
                bank, sid0, input_ids, beta_multiplier=beta_multiplier, logits_to_keep=1, cpu_ids_1d=c1
            )
            return lg0, [st0]

        if cpu_tids is None:
            cpu_tids = [int(x) for x in input_ids[:, 0].detach().cpu().tolist()]

        er_id_opt = self.cfg.effective_think_erase_token_id
        if self.cfg.enable_think_auto_erase and er_id_opt is not None:
            s_id = None if self.cfg.think_start_token_id is None else int(self.cfg.think_start_token_id)
            e_id = None if self.cfg.think_end_token_id is None else int(self.cfg.think_end_token_id)
            er_id = int(er_id_opt)
            end_flags: list[bool] = []
            in_flags: list[bool] = []
            for b_idx, sid in enumerate(slot_ids):
                tok = int(cpu_tids[b_idx])
                cur = bank.slots[sid].in_think
                if s_id is not None and tok == s_id:
                    cur = True
                is_erase = tok == er_id
                if is_erase or (e_id is not None and tok == e_id):
                    cur = False
                bank.slots[sid].in_think = cur
                end_flags.append(is_erase)
                in_flags.append(cur)
            end_mask = (
                torch.tensor([[f] for f in end_flags], dtype=torch.bool, device=input_ids.device)
                if any(end_flags)
                else None
            )
            in_think_mask = (
                torch.tensor([[f] for f in in_flags], dtype=torch.bool, device=input_ids.device)
                if (s_id is not None and any(in_flags))
                else None
            )
            force_sync_flags: list[bool] | None = end_flags
        else:
            end_mask = None
            in_think_mask = None
            force_sync_flags = None

        is_contig_prefix = slot_ids == list(range(bsz))
        idx_t = None if is_contig_prefix else torch.tensor(slot_ids, dtype=torch.long, device=input_ids.device)

        hidden = self.backbone.model.embed_tokens(input_ids)
        use_triton_fast = can_use_triton_rmsnorm(hidden)
        ev_m_slots = [0] * bsz
        ev_w_slots = [0] * bsz
        max_act_slots = [0] * bsz

        layers = self.backbone.model.layers
        n_layers = len(layers)
        final_norm = self.backbone.model.norm
        is_full_bank = is_contig_prefix and (bsz == bank.num_slots)

        if use_triton_fast and n_layers > 0:
            normed = triton_rmsnorm_1plw(hidden, layers[0].input_layernorm.weight, layers[0].input_layernorm.eps)
            for idx in range(n_layers):
                layer = layers[idx]
                if self.hf_config.layer_types[idx] == "linear_attention":
                    gst_bank = bank.gdn_bank[idx]
                    if is_full_bank:
                        gst_bank.seen_tokens = 1
                        attn_out, _ = self.gdn_wrappers[idx].forward_chunk(normed, running_state=gst_bank)
                    elif is_contig_prefix:
                        sub_gst = GDNLayerRunningState(
                            conv_state=gst_bank.conv_state[:bsz],
                            recurrent_state=gst_bank.recurrent_state[:bsz],
                            seen_tokens=1,
                        )
                        attn_out, _ = self.gdn_wrappers[idx].forward_chunk(normed, running_state=sub_gst)
                    else:
                        assert idx_t is not None
                        sub_gst = GDNLayerRunningState(
                            conv_state=gst_bank.conv_state.index_select(0, idx_t),
                            recurrent_state=gst_bank.recurrent_state.index_select(0, idx_t),
                            seen_tokens=1,
                        )
                        attn_out, _ = self.gdn_wrappers[idx].forward_chunk(normed, running_state=sub_gst)
                        gst_bank.conv_state.index_copy_(0, idx_t, sub_gst.conv_state)
                        gst_bank.recurrent_state.index_copy_(0, idx_t, sub_gst.recurrent_state)
                else:
                    pvs = [bank.slots[sid].pool_views[idx] for sid in slot_ids]
                    attn_out, st_list = self.ckv_attns[idx].forward_batched_decode_1tok(
                        normed,
                        pool_views=pvs,
                        think_end_mask=end_mask,
                        in_think_mask=in_think_mask,
                        beta_multiplier=beta_multiplier,
                        force_sync_punch_flags=force_sync_flags,
                    )
                    for b_idx, st_b in enumerate(st_list):
                        ev_m_slots[b_idx] += st_b["evicted_by_measure"]
                        ev_w_slots[b_idx] += st_b["evicted_by_watermark"]
                        if st_b["active_tokens"] > max_act_slots[b_idx]:
                            max_act_slots[b_idx] = st_b["active_tokens"]

                hidden, post_norm = triton_fused_add_rmsnorm_1plw(
                    hidden, attn_out, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.eps
                )
                mlp_out = self._forward_mlp_fast(
                    idx, layer.mlp, post_norm, use_triton_fast=True, is_mtl_decode_1=False
                )
                if idx + 1 < n_layers:
                    nxt_ln = layers[idx + 1].input_layernorm
                    hidden, normed = triton_fused_add_rmsnorm_1plw(hidden, mlp_out, nxt_ln.weight, nxt_ln.eps)
                else:
                    hidden, normed_final = triton_fused_add_rmsnorm_1plw(
                        hidden, mlp_out, final_norm.weight, final_norm.eps
                    )
            hidden = normed_final
        else:
            for idx, layer in enumerate(layers):
                residual = hidden
                normed = layer.input_layernorm(hidden)
                if self.hf_config.layer_types[idx] == "linear_attention":
                    gst_bank = bank.gdn_bank[idx]
                    if is_full_bank:
                        gst_bank.seen_tokens = 1
                        attn_out, _ = self.gdn_wrappers[idx].forward_chunk(normed, running_state=gst_bank)
                    elif is_contig_prefix:
                        sub_gst = GDNLayerRunningState(
                            conv_state=gst_bank.conv_state[:bsz],
                            recurrent_state=gst_bank.recurrent_state[:bsz],
                            seen_tokens=1,
                        )
                        attn_out, _ = self.gdn_wrappers[idx].forward_chunk(normed, running_state=sub_gst)
                    else:
                        assert idx_t is not None
                        sub_gst = GDNLayerRunningState(
                            conv_state=gst_bank.conv_state.index_select(0, idx_t),
                            recurrent_state=gst_bank.recurrent_state.index_select(0, idx_t),
                            seen_tokens=1,
                        )
                        attn_out, _ = self.gdn_wrappers[idx].forward_chunk(normed, running_state=sub_gst)
                        gst_bank.conv_state.index_copy_(0, idx_t, sub_gst.conv_state)
                        gst_bank.recurrent_state.index_copy_(0, idx_t, sub_gst.recurrent_state)
                else:
                    pvs = [bank.slots[sid].pool_views[idx] for sid in slot_ids]
                    attn_out, st_list = self.ckv_attns[idx].forward_batched_decode_1tok(
                        normed,
                        pool_views=pvs,
                        think_end_mask=end_mask,
                        in_think_mask=in_think_mask,
                        beta_multiplier=beta_multiplier,
                        force_sync_punch_flags=force_sync_flags,
                    )
                    for b_idx, st_b in enumerate(st_list):
                        ev_m_slots[b_idx] += st_b["evicted_by_measure"]
                        ev_w_slots[b_idx] += st_b["evicted_by_watermark"]
                        if st_b["active_tokens"] > max_act_slots[b_idx]:
                            max_act_slots[b_idx] = st_b["active_tokens"]
                hidden = residual + attn_out
                residual = hidden
                post_norm = layer.post_attention_layernorm(hidden)
                hidden = residual + self._forward_mlp_fast(
                    idx, layer.mlp, post_norm, use_triton_fast=False, is_mtl_decode_1=False
                )

            hidden = final_norm(hidden)
        logits = self.backbone.lm_head(hidden)

        out_stats: list[dict[str, int]] = []
        for b_idx, sid in enumerate(slot_ids):
            slot = bank.slots[sid]
            slot.seen_tokens += 1
            out_stats.append(
                {
                    "evicted_by_measure": ev_m_slots[b_idx],
                    "evicted_by_watermark": ev_w_slots[b_idx],
                    "max_layer_active_tokens": max_act_slots[b_idx],
                    "pool_allocated_blocks": slot.shared_pool.num_allocated,
                    "pool_free_blocks": slot.shared_pool.num_free,
                }
            )
        return logits, out_stats

    @torch.no_grad()
    def prefill_and_generate_stream(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 32,
        beta_multiplier: float = 1.0,
        reset_before: bool = True,
        eos_token_ids: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        if reset_before:
            self.reset_stream_state()
        seq_len = prompt_ids.size(1)
        c_sz = self.cfg.chunk_size
        last_logits = None
        agg_stats = {"evicted_by_measure": 0, "evicted_by_watermark": 0, "max_layer_active_tokens": 0}
        for s in range(0, seq_len, c_sz):
            chunk = prompt_ids[:, s : min(s + c_sz, seq_len)]
            last_logits, st = self.forward_stream_chunk(chunk, beta_multiplier=beta_multiplier, logits_to_keep=1)
            agg_stats["evicted_by_measure"] += st["evicted_by_measure"]
            agg_stats["evicted_by_watermark"] += st["evicted_by_watermark"]
            agg_stats["max_layer_active_tokens"] = max(agg_stats["max_layer_active_tokens"], st["max_layer_active_tokens"])

        assert last_logits is not None
        if max_new_tokens <= 0:
            return prompt_ids.new_empty((prompt_ids.size(0), 0)), agg_stats
        generated: list[torch.Tensor] = []
        next_tok = last_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        eos_set = set(eos_token_ids) if eos_token_ids else None
        for step in range(max_new_tokens):
            generated.append(next_tok)
            if eos_set is not None and next_tok.numel() == 1 and int(next_tok.item()) in eos_set:
                break
            if step + 1 >= max_new_tokens:
                break
            logits_step, st = self.forward_stream_chunk(next_tok, beta_multiplier=beta_multiplier, logits_to_keep=1)
            agg_stats["evicted_by_measure"] += st["evicted_by_measure"]
            agg_stats["evicted_by_watermark"] += st["evicted_by_watermark"]
            agg_stats["max_layer_active_tokens"] = max(agg_stats["max_layer_active_tokens"], st["max_layer_active_tokens"])
            next_tok = logits_step[:, -1, :].argmax(dim=-1, keepdim=True)

        out_ids = torch.cat(generated, dim=1) if generated else prompt_ids.new_empty((prompt_ids.size(0), 0))
        return out_ids, agg_stats


    def save_dmem(self, path: str | Path) -> Path:
        if self.shared_pool is None:
            raise RuntimeError("Static runtime pool is not initialized")
        ordered_views = [self.pool_views[k] for k in sorted(self.pool_views.keys())]
        return save_hybrid_dmem(path, self.cfg.model_name_or_path, ordered_views, self.gdn_states)

    def load_dmem(self, path: str | Path) -> dict[str, Any]:
        if self.shared_pool is None:
            self.init_static_runtime()
        assert self.shared_pool is not None
        ordered_views = [self.pool_views[k] for k in sorted(self.pool_views.keys())]
        return load_hybrid_dmem(path, self.shared_pool, ordered_views, self.gdn_states)

    @staticmethod
    def load_unmodified_qwen35_causal_lm(
        ckpt_dir: str | Path,
        dsoft_cfg: Qwen35DeltaSoftmaxConfig | None = None,
        device: str | torch.device = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> Qwen3_5ForCausalLM:
        """Loads 100% unmodified pure-text Qwen3_5ForCausalLM from checkpoint (stripping vision/MTP on CPU)."""
        root = Path(ckpt_dir)
        if dsoft_cfg is None:
            dsoft_cfg = Qwen35DeltaSoftmaxConfig.from_json(root / "config.json")
        hf_cfg = dsoft_cfg.build_hf_text_config()

        with torch.device("meta"):
            hf_lm = Qwen3_5ForCausalLM(hf_cfg)

        param_and_buf_keys = {
            k for k, _ in hf_lm.named_parameters(remove_duplicate=False)
        } | {k for k, _ in hf_lm.named_buffers(remove_duplicate=False)}
        loaded_keys: set[str] = set()

        def _set_leaf_tensor(root_mod: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
            parts = dotted.split(".")
            cur = root_mod
            for p in parts[:-1]:
                cur = getattr(cur, p)
            leaf = parts[-1]
            existing = getattr(cur, leaf)
            cast_t = tensor.to(dtype=compute_dtype if tensor.is_floating_point() and leaf != "A_log" else tensor.dtype)
            if isinstance(existing, nn.Parameter):
                setattr(cur, leaf, nn.Parameter(cast_t, requires_grad=False))
            else:
                cur.register_buffer(leaf, cast_t, persistent=True)

        for mapped_key, cpu_tensor in iter_pure_text_safetensor_tensors(root):
            if mapped_key in param_and_buf_keys:
                _set_leaf_tensor(hf_lm, mapped_key, cpu_tensor)
                loaded_keys.add(mapped_key)

        if hf_cfg.tie_word_embeddings and "lm_head.weight" not in loaded_keys and "model.embed_tokens.weight" in loaded_keys:
            hf_lm.lm_head.weight = hf_lm.model.embed_tokens.weight

        rotary_cls = type(hf_lm.model.rotary_emb)
        try:
            hf_lm.model.rotary_emb = rotary_cls(config=hf_cfg, device="cpu")
        except TypeError:
            hf_lm.model.rotary_emb = rotary_cls(config=hf_cfg)
        return hf_lm.to(device=device)

    @classmethod
    def from_qwen35_checkpoint(
        cls,
        ckpt_dir: str | Path,
        dsoft_cfg: Qwen35DeltaSoftmaxConfig | None = None,
        device: str | torch.device = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
        attach_lora: bool = False,
    ) -> Qwen35DeltaSoftmaxForCausalLM:
        """Zero-OOM shard-streaming loader: strips vision & MTP weights on CPU and quantizes before GPU move."""
        root = Path(ckpt_dir)
        if dsoft_cfg is None:
            dsoft_cfg = Qwen35DeltaSoftmaxConfig.from_json(root / "config.json")
        hf_lm = cls.load_unmodified_qwen35_causal_lm(
            root,
            dsoft_cfg=dsoft_cfg,
            device="cpu",
            compute_dtype=compute_dtype,
        )

        dsoft_model = cls(dsoft_cfg, hf_causal_lm=hf_lm, attach_lora=attach_lora)
        if dsoft_cfg.quant_mode != "none" and not attach_lora:
            quantize_backbone_linears_inplace(
                dsoft_model.backbone.model,
                quant_mode=dsoft_cfg.quant_mode,
                compute_dtype=compute_dtype,
                int4_group_size=dsoft_cfg.int4_group_size,
                device=device,
            )
        dsoft_model.to(device=device)
        for ckv in dsoft_model.ckv_attns.values():
            ckv.erase_kernel.to(device=device)
        return dsoft_model

    def expected_erasure_state_keys(self) -> set[str]:
        """Returns the exact set of tensor keys owned by all attached erasure modules."""
        keys: set[str] = set()
        for l_idx, ckv in self.ckv_attns.items():
            prefix = f"backbone.model.layers.{l_idx}.self_attn.erase_kernel."
            for k in ckv.erase_kernel.state_dict().keys():
                keys.add(prefix + k)
        return keys

    def load_erasure_checkpoint(
        self,
        ckpt_path: str | Path,
        strict: bool = False,
        validate_erasure_keys: bool = True,
    ) -> list[str]:
        """Loads the 33.96M-parameter (0.38%) Delta-Softmax erasure module weights (.safetensors)."""
        from safetensors.torch import load_file

        tensors = load_file(str(ckpt_path), device="cpu")
        if validate_erasure_keys:
            expected = self.expected_erasure_state_keys()
            loaded = set(tensors.keys())
            missing_erasure = sorted(expected - loaded)
            unexpected_erasure = sorted(loaded - expected)
            if missing_erasure or unexpected_erasure:
                raise ValueError(
                    f"Erasure checkpoint key mismatch in {ckpt_path}: "
                    f"{len(missing_erasure)} missing (e.g. {missing_erasure[:3]}), "
                    f"{len(unexpected_erasure)} unexpected (e.g. {unexpected_erasure[:3]})"
                )
            for k, t in tensors.items():
                if t.is_floating_point() and not torch.isfinite(t).all():
                    raise ValueError(f"Non-finite values in erasure tensor {k!r} from {ckpt_path}")
        missing, _ = self.load_state_dict(tensors, strict=strict)
        if any(k.endswith("adaptive_min_margin") for k in tensors):
            for ckv in self.ckv_attns.values():
                if hasattr(ckv.erase_kernel, "_floor_seeded"):
                    ckv.erase_kernel._floor_seeded.fill_(True)
        return list(missing)

    @classmethod
    def from_pretrained(
        cls,
        erasure_model_name_or_path: str | Path = "pgg3/Qwen3.5-9B-DeltaSoftmax",
        base_model_name_or_path: str | Path | None = None,
        *,
        pool_mb: float = 2048.0,
        kv_dtype: str = "bf16",
        quant_mode: str = "none",
        device: str | torch.device = "cuda",
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "Qwen35DeltaSoftmaxForCausalLM":
        """Loads frozen Qwen3.5-9B + Delta-Softmax erasure module from Hugging Face Hub or local paths."""
        from huggingface_hub import hf_hub_download, snapshot_download

        erasure_path = Path(erasure_model_name_or_path)
        cfg_file: Path | None = None
        weights_file: Path | None = None

        if erasure_path.is_file():
            weights_file = erasure_path
            sibling_cfg = erasure_path.parent / "qwen35_9b_deltasoftmax.json"
            if sibling_cfg.exists():
                cfg_file = sibling_cfg
            elif (erasure_path.parent / "config.json").exists():
                cfg_file = erasure_path.parent / "config.json"
        elif erasure_path.is_dir():
            for cand in ("model.safetensors", "erasure_sidecar.safetensors"):
                if (erasure_path / cand).exists():
                    weights_file = erasure_path / cand
                    break
            for cand_cfg in ("qwen35_9b_deltasoftmax.json", "config.json"):
                if (erasure_path / cand_cfg).exists():
                    cfg_file = erasure_path / cand_cfg
                    break
        else:
            repo_id = str(erasure_model_name_or_path)
            cfg_file = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
            weights_file = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors"))

        if cfg_file is not None:
            dsoft_cfg = Qwen35DeltaSoftmaxConfig.from_json(cfg_file)
        else:
            default_cfg = Path(__file__).resolve().parents[2] / "configs" / "qwen35_9b_deltasoftmax.json"
            dsoft_cfg = Qwen35DeltaSoftmaxConfig.from_json(default_cfg)

        dsoft_cfg.pool_mb = float(pool_mb)
        dsoft_cfg.kv_dtype = str(kv_dtype)
        dsoft_cfg.quant_mode = str(quant_mode)

        base_ref = str(base_model_name_or_path or dsoft_cfg.model_name_or_path)
        base_dir = Path(base_ref)
        if not base_dir.exists():
            base_dir = Path(
                snapshot_download(
                    repo_id=base_ref,
                    ignore_patterns=["*visual*", "*mtp*"],
                )
            )

        model = cls.from_qwen35_checkpoint(
            base_dir,
            dsoft_cfg=dsoft_cfg,
            device=device,
            compute_dtype=compute_dtype,
            attach_lora=False,
        )
        if weights_file is None:
            raise FileNotFoundError(f"Could not locate erasure .safetensors under {erasure_model_name_or_path}")
        model.load_erasure_checkpoint(weights_file, strict=False)
        for ckv in model.ckv_attns.values():
            ckv.erase_kernel.to(device=device)
        model.eval()
        model.init_static_runtime(device=device, compute_dtype=compute_dtype)
        return model
