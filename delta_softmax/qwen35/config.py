from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

VALID_QUANT_MODES = ("none", "int8", "fp8", "int4")
VALID_KV_DTYPES = ("bf16", "fp16", "fp8", "fp32")
VALID_CLOCK_MODES = ("wall_rope", "intra_unit_survival_rope", "survival_rope", "soft_mass_rope")
VALID_EVICTION_POLICIES = ("measure", "sliding_window", "full_kv")


@dataclass
class Qwen35DeltaSoftmaxConfig:
    model_name_or_path: str = "Qwen/Qwen3.5-9B"
    text_config_dict: dict[str, Any] = field(default_factory=dict)
    pool_mb: float = 2048.0
    max_blocks_override: int | None = None
    kv_dtype: str = "bf16"
    quant_mode: str = "none"
    int4_group_size: int = 128
    block_size: int = 16
    chunk_size: int = 512
    train_chunk_size: int = 0
    train_max_pages_per_layer: int = 0
    erase_dim: int = 128
    erase_bias_max_norm: float = 0.35
    use_think_carrier: bool = True
    gamma_open_target: float = 0.60
    gamma_open_weight: float = 0.05
    init_margin: float = 0.27
    min_margin: float = 0.24
    adaptive_margin_quantile: float = 0.99
    adaptive_margin_momentum: float = 0.10
    adaptive_nonlocal_dist: int = 128
    erase_qk_corr_init: float = 0.88
    stiefel_erase_proj: bool = True
    use_key_salience: bool = True
    gamma_floor: float = 0.15
    init_write_bias: float = 1.5
    init_erase_scale: float = 4.0
    init_beta_bias: float = -4.5
    zero_drift_weight: float = 0.05
    zd_chunk_size: int = 2048
    chunk_checkpointing: bool = True
    gradient_checkpointing: bool = True
    ce_chunk_size: int = 1024
    evict_eps: float = 0.01
    sink_blocks: int = 4
    recent_blocks: int = 16
    clock_mode: str = "intra_unit_survival_rope"
    eviction_policy: str = "measure"
    think_start_token_id: int | None = 248068
    think_end_token_id: int | None = 248069
    think_erase_token_id: int | None = None
    enable_think_auto_erase: bool = True
    lora_r: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    shadow_capacity: int = 32
    shadow_temp: float = 1.0
    target_active_tokens: int = 32768

    def __post_init__(self) -> None:
        if self.quant_mode not in VALID_QUANT_MODES:
            raise ValueError(f"Unsupported quant_mode={self.quant_mode!r}, expected {VALID_QUANT_MODES}")
        if self.kv_dtype not in VALID_KV_DTYPES:
            raise ValueError(f"Unsupported kv_dtype={self.kv_dtype!r}, expected {VALID_KV_DTYPES}")
        if self.clock_mode not in VALID_CLOCK_MODES:
            raise ValueError(f"Unsupported clock_mode={self.clock_mode!r}, expected {VALID_CLOCK_MODES}")
        if self.eviction_policy not in VALID_EVICTION_POLICIES:
            raise ValueError(
                f"Unsupported eviction_policy={self.eviction_policy!r}, expected {VALID_EVICTION_POLICIES}"
            )
        if self.block_size <= 0 or self.chunk_size <= 0 or self.chunk_size % self.block_size != 0:
            raise ValueError("chunk_size and block_size must be positive and chunk_size % block_size == 0")
        if self.train_chunk_size < 0 or (self.train_chunk_size > 0 and self.train_chunk_size % self.block_size != 0):
            raise ValueError("train_chunk_size must be 0 or a positive multiple of block_size")
        if not (0.0 <= self.min_margin < 0.99):
            raise ValueError(f"min_margin must be in [0, 0.99), got {self.min_margin}")
        if not (0.0 <= self.adaptive_margin_quantile < 1.0):
            raise ValueError(f"adaptive_margin_quantile must be in [0, 1.0), got {self.adaptive_margin_quantile}")
        if not (0.0 <= self.gamma_floor < 0.99):
            raise ValueError(f"gamma_floor must be in [0, 0.99), got {self.gamma_floor}")

    def build_hf_text_config(self) -> Qwen3_5TextConfig:
        raw = dict(self.text_config_dict)
        rope_params = dict(raw.get("rope_parameters") or {})
        rope_params.setdefault("rope_type", "default")
        rope_params.setdefault("rope_theta", 10000000.0)
        rope_params.setdefault("partial_rotary_factor", 0.25)
        head_dim = int(raw.get("head_dim", 256))
        rotary_half = int(head_dim * float(rope_params["partial_rotary_factor"])) // 2
        if "mrope_section" not in rope_params:
            s0 = rotary_half // 3
            s1 = rotary_half // 3
            s2 = rotary_half - s0 - s1
            rope_params["mrope_section"] = [s0, s1, s2]
        raw["rope_parameters"] = rope_params
        raw["partial_rotary_factor"] = float(rope_params["partial_rotary_factor"])
        interval = int(raw.pop("full_attention_interval", 4))
        num_layers = int(raw.get("num_hidden_layers", 32))
        if raw.get("layer_types") is None:
            raw["layer_types"] = [
                "linear_attention" if bool((i + 1) % interval) else "full_attention"
                for i in range(num_layers)
            ]
        return Qwen3_5TextConfig(**raw)

    @property
    def num_full_attention_layers(self) -> int:
        tc = self.build_hf_text_config()
        return sum(1 for t in tc.layer_types if t == "full_attention")

    @property
    def num_linear_attention_layers(self) -> int:
        tc = self.build_hf_text_config()
        return sum(1 for t in tc.layer_types if t == "linear_attention")

    def kv_element_bytes(self) -> int:
        if self.kv_dtype == "fp8":
            return 1
        if self.kv_dtype == "fp32":
            return 4
        return 2

    def kv_torch_dtype(self) -> torch.dtype:
        if self.kv_dtype == "fp8":
            return torch.float8_e4m3fn
        if self.kv_dtype == "fp32":
            return torch.float32
        if self.kv_dtype == "fp16":
            return torch.float16
        return torch.bfloat16

    def bytes_per_physical_block(self) -> int:
        tc = self.build_hf_text_config()
        h_kv = int(tc.num_key_value_heads)
        d = int(tc.head_dim)
        b = int(self.block_size)
        kv_bytes = 2 * h_kv * b * d * self.kv_element_bytes()
        kv_scale_bytes = (2 * h_kv * b * 4) if self.kv_dtype == "fp8" else 0
        # Pure StreamingLLM (Sink + FIFO Sliding Window) carries zero erase-kernel metadata,
        # granting it exact pure-KV byte parity (+3.3% more tokens than Constant-KV at the same pool_mb).
        if self.eviction_policy in ("sliding_window", "full_kv"):
            meta_bytes = 0
        else:
            meta_bytes = h_kv * self.erase_dim * 4 + 2 * h_kv * 4
        return kv_bytes + kv_scale_bytes + meta_bytes

    @property
    def effective_think_erase_token_id(self) -> int | None:
        if self.think_erase_token_id is not None:
            return self.think_erase_token_id
        if self.think_end_token_id == 248069:
            return 248046
        return self.think_end_token_id

    @property
    def is_unlimited_pool(self) -> bool:
        return self.pool_mb <= 0.0 and (self.max_blocks_override is None or self.max_blocks_override <= 0)

    def compute_pool_capacity_blocks(self) -> int:
        if self.max_blocks_override is not None and self.max_blocks_override > 0:
            return int(self.max_blocks_override)
        n_full = max(1, self.num_full_attention_layers)
        min_blocks = n_full * max(4, self.sink_blocks + self.recent_blocks + 2)
        if self.is_unlimited_pool:
            return max(min_blocks, 4096)
        budget_bytes = int(self.pool_mb * 1024.0 * 1024.0)
        bpb = self.bytes_per_physical_block()
        return max(min_blocks, budget_bytes // bpb)

    def estimate_memory_summary(self) -> dict[str, float | int]:
        tc = self.build_hf_text_config()
        cap_blocks = self.compute_pool_capacity_blocks()
        bpb = self.bytes_per_physical_block()
        pool_actual_mb = (cap_blocks * bpb) / (1024.0 * 1024.0)
        n_full = max(1, self.num_full_attention_layers)
        n_lin = self.num_linear_attention_layers
        tokens_per_full_layer = (cap_blocks // n_full) * self.block_size
        gdn_state_elems = (
            n_lin
            * int(tc.linear_num_value_heads)
            * int(tc.linear_key_head_dim)
            * int(tc.linear_value_head_dim)
        )
        gdn_conv_elems = (
            n_lin
            * (int(tc.linear_key_head_dim) * int(tc.linear_num_key_heads) * 2 + int(tc.linear_value_head_dim) * int(tc.linear_num_value_heads))
            * max(1, int(tc.linear_conv_kernel_dim) - 1)
        )
        gdn_state_mb = (gdn_state_elems * 4 + gdn_conv_elems * 2) / (1024.0 * 1024.0)
        return {
            "num_full_attention_layers": n_full,
            "num_linear_attention_layers": n_lin,
            "unlimited_pool": self.is_unlimited_pool,
            "pool_capacity_blocks": cap_blocks,
            "pool_allocated_mb": round(pool_actual_mb, 3),
            "gdn_recurrent_state_mb": round(gdn_state_mb, 3),
            "active_tokens_per_full_attn_layer": -1 if self.is_unlimited_pool else tokens_per_full_layer,
        }

    @classmethod
    def from_json(cls, path: str | Path) -> Qwen35DeltaSoftmaxConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen35DeltaSoftmaxConfig:
        if "delta_softmax" in raw or "constant_kv" in raw:
            ckv = dict(raw.get("delta_softmax") or raw["constant_kv"])
            text_cfg = dict(raw.get("text_config") or {})
            return cls(
                model_name_or_path=str(raw.get("model_name_or_path", "Qwen/Qwen3.5-9B")),
                text_config_dict=text_cfg,
                **ckv,
            )
        text_cfg = dict(raw["text_config"]) if "text_config" in raw else dict(raw)
        for drop_k in ("model_type", "transformers_version", "architectures", "torch_dtype", "dtype"):
            text_cfg.pop(drop_k, None)
        return cls(text_config_dict=text_cfg)
