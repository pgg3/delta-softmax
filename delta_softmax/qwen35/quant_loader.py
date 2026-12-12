from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from delta_softmax.qwen35.kernels_metal import can_use_metal_int8_gemv, metal_int8_gemv_bf16


class LoRALinear(nn.Module):
    """Mergeable zero-init LoRA wrapper so step-0 outputs match frozen base bit-for-bit."""

    def __init__(
        self,
        base_layer: nn.Module,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not hasattr(base_layer, "in_features") or not hasattr(base_layer, "out_features"):
            raise TypeError(f"Unsupported base_layer type for LoRA: {type(base_layer)}")
        self.base_layer = base_layer
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, r))
        self.lora_scale: float = 1.0
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        ref_param = next(base_layer.parameters(), None)
        ref_buf = next(base_layer.buffers(), None)
        dev = ref_param.device if ref_param is not None else (ref_buf.device if ref_buf is not None else torch.device("cpu"))
        self.lora_a = nn.Parameter(torch.empty((self.r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    @torch.no_grad()
    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.r <= 0 or self.lora_scale == 0.0:
            return base_out
        x_f = self.drop(x.float())
        delta = F.linear(F.linear(x_f, self.lora_a), self.lora_b) * (self.scaling * float(self.lora_scale))
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def merge_into_linear(self, dtype: torch.dtype = torch.bfloat16) -> nn.Linear:
        if isinstance(self.base_layer, nn.Linear):
            w = self.base_layer.weight.detach().float()
            bias = self.base_layer.bias.detach().clone() if self.base_layer.bias is not None else None
        elif hasattr(self.base_layer, "dequantize_weight"):
            w = self.base_layer.dequantize_weight().float()
            bias = self.base_layer.bias.detach().clone() if getattr(self.base_layer, "bias", None) is not None else None
        else:
            raise TypeError(f"Cannot merge LoRA into {type(self.base_layer)}")
        eff_scale = self.scaling * float(self.lora_scale)
        merged_w = (w + (self.lora_b.float() @ self.lora_a.float()) * eff_scale if eff_scale != 0.0 else w).to(dtype)
        out = nn.Linear(self.in_features, self.out_features, bias=bias is not None, device=merged_w.device, dtype=dtype)
        out.weight.copy_(merged_w)
        if bias is not None and out.bias is not None:
            out.bias.copy_(bias.to(dtype))
        return out


class Int8WeightOnlyLinear(nn.Module):
    """Per-channel symmetric INT8 weight-only linear layer (~1 byte/param, near-zero accuracy loss)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, device=None, compute_dtype=torch.bfloat16) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = compute_dtype
        self.register_buffer("weight_q", torch.zeros((out_features, in_features), dtype=torch.int8, device=device))
        self.register_buffer("scale", torch.ones((out_features, 1), dtype=torch.float32, device=device))
        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=compute_dtype, device=device))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_float(cls, linear: nn.Linear, compute_dtype: torch.dtype = torch.bfloat16, device=None) -> Int8WeightOnlyLinear:
        target_dev = device if device is not None else linear.weight.device
        w = linear.weight.detach().float()
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = amax / 127.0
        wq = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None, device=target_dev, compute_dtype=compute_dtype)
        mod.weight_q.copy_(wq.to(target_dev))
        mod.scale.copy_(scale.to(target_dev))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(device=target_dev, dtype=compute_dtype))
        return mod

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        return (self.weight_q.to(dt) * self.scale.to(dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if can_use_metal_int8_gemv(x, self.in_features):
            return metal_int8_gemv_bf16(x, self.weight_q, self.scale, self.bias)
        w = self.dequantize_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class Fp8WeightOnlyLinear(nn.Module):
    """Per-channel FP8 (E4M3FN) weight-only linear layer (~1 byte/param on Ada/Blackwell/Hopper)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, device=None, compute_dtype=torch.bfloat16) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = compute_dtype
        self.register_buffer("weight_fp8", torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn, device=device))
        self.register_buffer("scale", torch.ones((out_features, 1), dtype=torch.float32, device=device))
        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=compute_dtype, device=device))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_float(cls, linear: nn.Linear, compute_dtype: torch.dtype = torch.bfloat16, device=None) -> Fp8WeightOnlyLinear:
        target_dev = device if device is not None else linear.weight.device
        fmax = float(torch.finfo(torch.float8_e4m3fn).max)
        w = linear.weight.detach().float()
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = amax / fmax
        w_scaled = (w / scale).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
        mod = cls(linear.in_features, linear.out_features, bias=linear.bias is not None, device=target_dev, compute_dtype=compute_dtype)
        mod.weight_fp8.copy_(w_scaled.to(target_dev))
        mod.scale.copy_(scale.to(target_dev))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(device=target_dev, dtype=compute_dtype))
        return mod

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        return self.weight_fp8.to(dt) * self.scale.to(dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class Int4GroupWeightOnlyLinear(nn.Module):
    """Packed symmetric INT4 group-wise weight-only linear (~0.5 byte/param fallback for tight VRAM)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = False,
        device=None,
        compute_dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        if in_features % 2 != 0:
            raise ValueError("in_features must be even for packed INT4")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = min(int(group_size), self.in_features)
        if self.in_features % self.group_size != 0:
            self.group_size = math.gcd(self.in_features, self.group_size) or 2
        num_groups = self.in_features // self.group_size
        self.compute_dtype = compute_dtype
        self.register_buffer("weight_packed", torch.zeros((out_features, in_features // 2), dtype=torch.uint8, device=device))
        self.register_buffer("scale", torch.ones((out_features, num_groups), dtype=compute_dtype, device=device))
        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=compute_dtype, device=device))
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_float(
        cls,
        linear: nn.Linear,
        group_size: int = 128,
        compute_dtype: torch.dtype = torch.bfloat16,
        device=None,
    ) -> Int4GroupWeightOnlyLinear:
        target_dev = device if device is not None else linear.weight.device
        mod = cls(
            linear.in_features,
            linear.out_features,
            group_size=group_size,
            bias=linear.bias is not None,
            device=target_dev,
            compute_dtype=compute_dtype,
        )
        g = mod.group_size
        ng = mod.in_features // g
        w = linear.weight.detach().float().view(mod.out_features, ng, g)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = amax / 7.0
        q = torch.clamp(torch.round(w / scale), -8, 7).to(torch.int16) + 8
        q_flat = q.view(mod.out_features, mod.in_features)
        low = (q_flat[:, 0::2] & 0x0F).to(torch.uint8)
        high = ((q_flat[:, 1::2] & 0x0F) << 4).to(torch.uint8)
        packed = low | high
        mod.weight_packed.copy_(packed.to(target_dev))
        mod.scale.copy_(scale.squeeze(-1).to(device=target_dev, dtype=compute_dtype))
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(device=target_dev, dtype=compute_dtype))
        return mod

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        low = (self.weight_packed & 0x0F).to(torch.int8) - 8
        high = ((self.weight_packed >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack([low, high], dim=-1).view(self.out_features, self.in_features).to(dt)
        g = self.group_size
        ng = self.in_features // g
        w = unpacked.view(self.out_features, ng, g) * self.scale.to(dt).unsqueeze(-1)
        return w.view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_linear_module(
    linear: nn.Linear,
    quant_mode: str,
    compute_dtype: torch.dtype = torch.bfloat16,
    int4_group_size: int = 128,
    device: str | torch.device | None = None,
) -> nn.Module:
    if quant_mode == "none":
        return linear.to(device=device, dtype=compute_dtype) if device is not None else linear.to(dtype=compute_dtype)
    if quant_mode == "int8":
        return Int8WeightOnlyLinear.from_float(linear, compute_dtype=compute_dtype, device=device)
    if quant_mode == "fp8":
        return Fp8WeightOnlyLinear.from_float(linear, compute_dtype=compute_dtype, device=device)
    if quant_mode == "int4":
        return Int4GroupWeightOnlyLinear.from_float(
            linear, group_size=int4_group_size, compute_dtype=compute_dtype, device=device
        )
    raise ValueError(f"Unsupported quant_mode: {quant_mode!r}")


def should_skip_qwen35_key(raw_key: str) -> bool:
    return (
        raw_key.startswith("model.visual.")
        or raw_key.startswith("visual.")
        or raw_key.startswith("mtp.")
    )


def remap_qwen35_text_key(raw_key: str) -> str:
    if raw_key.startswith("model.language_model."):
        return "model." + raw_key[len("model.language_model."):]
    if raw_key.startswith("language_model."):
        return "model." + raw_key[len("language_model."):]
    return raw_key


def iter_pure_text_safetensor_tensors(ckpt_dir: str | Path) -> Iterable[tuple[str, torch.Tensor]]:
    """Streams pure-text tensors from Qwen3.5 safetensors on CPU while skipping vision & MTP weights."""
    root = Path(ckpt_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.exists():
        index_data = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        shards_to_keys: dict[str, list[str]] = {}
        for k, shard_name in weight_map.items():
            if not should_skip_qwen35_key(k):
                shards_to_keys.setdefault(shard_name, []).append(k)
        for shard_name, keys in shards_to_keys.items():
            with safe_open(str(root / shard_name), framework="pt", device="cpu") as f:
                for raw_k in keys:
                    yield remap_qwen35_text_key(raw_k), f.get_tensor(raw_k)
        return

    single_path = root / "model.safetensors"
    if not single_path.exists():
        safetensor_files = sorted(root.glob("*.safetensors"))
        if not safetensor_files:
            raise FileNotFoundError(f"No safetensors found in {root}")
        for sf in safetensor_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for raw_k in f.keys():
                    if not should_skip_qwen35_key(raw_k):
                        yield remap_qwen35_text_key(raw_k), f.get_tensor(raw_k)
        return

    with safe_open(str(single_path), framework="pt", device="cpu") as f:
        for raw_k in f.keys():
            if not should_skip_qwen35_key(raw_k):
                yield remap_qwen35_text_key(raw_k), f.get_tensor(raw_k)


@torch.no_grad()
def quantize_backbone_linears_inplace(
    root_module: nn.Module,
    quant_mode: str,
    compute_dtype: torch.dtype = torch.bfloat16,
    int4_group_size: int = 128,
    device: str | torch.device | None = None,
    skip_name_substrings: tuple[str, ...] = ("lm_head", "erase_kernel", "lora_"),
) -> int:
    if quant_mode == "none":
        return 0
    replaced = 0
    for parent_name, parent in list(root_module.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if any(tok in full_name for tok in skip_name_substrings):
                continue
            if isinstance(child, nn.Linear):
                q_mod = quantize_linear_module(
                    child,
                    quant_mode=quant_mode,
                    compute_dtype=compute_dtype,
                    int4_group_size=int4_group_size,
                    device=device,
                )
                setattr(parent, child_name, q_mod)
                replaced += 1
    return replaced
