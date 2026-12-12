#!/usr/bin/env python3
"""Minimal inference and constant-memory (0.0 B/tok) benchmark entry for Qwen3.5-9B-DeltaSoftmax.

Modes:
  1. --mode smoke        : Fast CPU/MPS/CUDA verification (<512 MB RAM, zero external downloads)
  2. --mode generate     : Long-context generation with Qwen/Qwen3.5-9B + pgg3/Qwen3.5-9B-DeltaSoftmax
  3. --mode profile-262k : Single-GPU 4K -> 262K 0.0 B/tok memory & decode throughput profiler
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoTokenizer

from delta_softmax import Qwen35DeltaSoftmaxConfig, Qwen35DeltaSoftmaxForCausalLM


def _slope(xs: list[int], ys: list[int]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return float(num / den) if den > 0 else 0.0


def _measure_decode_ms(step_fn, device: torch.device, steps: int = 16, warmup: int = 16) -> float:
    for _ in range(warmup):
        step_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        step_fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return round(((time.perf_counter() - t0) * 1000.0) / steps, 3)


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_smoke(device_str: str, quant_mode: str = "none") -> None:
    from delta_softmax.qwen35.kernels_metal import HAS_MPS_SHADER

    cfg_path = REPO_ROOT / "configs" / "qwen35_tiny_smoke.json"
    cfg = Qwen35DeltaSoftmaxConfig.from_json(cfg_path)
    cfg.pool_mb = 0.25  # tight static cap to trigger 0.0 B/tok reclamation over 2,048 tokens
    cfg.quant_mode = quant_mode
    dev = torch.device(device_str)
    dtype = torch.bfloat16 if dev.type in ("cuda", "mps") else torch.float32

    model = Qwen35DeltaSoftmaxForCausalLM(cfg, attach_lora=False).to(device=dev, dtype=dtype)
    if quant_mode != "none":
        model.merge_lora_and_quantize(quant_mode=quant_mode, compute_dtype=dtype, device=dev)
        model.to(device=dev)
    for ckv in model.ckv_attns.values():
        ckv.erase_kernel.to(device=dev)
    model.eval()
    model.init_static_runtime(device=dev, compute_dtype=dtype)
    assert model.shared_pool is not None

    cap_bytes_before = model.shared_pool.allocated_bytes()
    g = torch.Generator(device="cpu").manual_seed(42)
    prompt_ids = torch.randint(10, 1000, (1, 2048), generator=g, dtype=torch.long).to(dev)
    gen_ids, stats = model.prefill_and_generate_stream(prompt_ids, max_new_tokens=16)
    cap_bytes_after = model.shared_pool.allocated_bytes()

    report = {
        "mode": "smoke",
        "device": str(dev),
        "quant_mode": quant_mode,
        "apple_metal_jit_enabled": bool(dev.type == "mps" and HAS_MPS_SHADER),
        "streamed_tokens": int(prompt_ids.size(1) + gen_ids.size(1)),
        "pool_allocated_bytes_start": cap_bytes_before,
        "pool_allocated_bytes_end": cap_bytes_after,
        "marginal_bytes_per_token": round((cap_bytes_after - cap_bytes_before) / 2064.0, 4),
        "evicted_by_measure": stats["evicted_by_measure"],
        "evicted_by_watermark": stats["evicted_by_watermark"],
        "max_layer_active_tokens": stats["max_layer_active_tokens"],
    }
    assert cap_bytes_after == cap_bytes_before, "Expected strict 0.0 B/tok constant-memory pool!"
    print(json.dumps(report, indent=2))


@torch.no_grad()
def run_generate(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    model = Qwen35DeltaSoftmaxForCausalLM.from_pretrained(
        erasure_model_name_or_path=args.erasure_model,
        base_model_name_or_path=args.base_model,
        pool_mb=args.pool_mb,
        kv_dtype=args.kv_dtype,
        quant_mode=args.quant_mode,
        device=dev,
        compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(dev)
    eos_ids = (int(tokenizer.eos_token_id),) if tokenizer.eos_token_id is not None else None
    gen_ids, stats = model.prefill_and_generate_stream(
        input_ids, max_new_tokens=args.max_new_tokens, eos_token_ids=eos_ids
    )
    reply = tokenizer.decode(gen_ids[0], skip_special_tokens=False)
    print(reply)
    print("\n--- Active Memory Telemetry ---")
    print(json.dumps(stats, indent=2))


@torch.no_grad()
def run_profile_262k(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    model = Qwen35DeltaSoftmaxForCausalLM.from_pretrained(
        erasure_model_name_or_path=args.erasure_model,
        base_model_name_or_path=args.base_model,
        pool_mb=args.pool_mb,
        kv_dtype=args.kv_dtype,
        quant_mode=args.quant_mode,
        device=dev,
        compute_dtype=torch.bfloat16,
    )
    assert model.shared_pool is not None
    bpb = model.cfg.bytes_per_physical_block()
    gdn_bytes = sum(
        st.conv_state.numel() * st.conv_state.element_size()
        + st.recurrent_state.numel() * st.recurrent_state.element_size()
        for st in model.gdn_states.values()
    )

    checkpoints = [int(x) for x in args.lengths.split(",") if x.strip()]
    max_tok = max(checkpoints)
    g = torch.Generator(device="cpu").manual_seed(20261205)
    stream_ids = torch.randint(100, 32000, (1, max_tok), generator=g, dtype=torch.long)
    stream_cpu_1d = stream_ids[0].tolist()

    model.reset_stream_state()
    points = []
    pos = 0
    c_sz = model.cfg.chunk_size
    one_tok = torch.tensor([[256]], dtype=torch.long, device=dev)

    for cp in sorted(checkpoints):
        while pos < cp:
            nxt = min(pos + c_sz, cp)
            ch = stream_ids[:, pos:nxt].to(dev)
            model.forward_stream_chunk(ch, logits_to_keep=1, cpu_ids_1d=stream_cpu_1d[pos:nxt])
            pos = nxt
        alloc_bytes = int(model.shared_pool.capacity * bpb) + gdn_bytes
        active_bytes = int(model.shared_pool.num_allocated * bpb) + gdn_bytes
        dec_ms = _measure_decode_ms(
            lambda: model.forward_stream_chunk(one_tok, logits_to_keep=1, cpu_ids_1d=[256]),
            dev,
            steps=16,
            warmup=16,
        )
        pos += 32
        points.append(
            {
                "tokens": cp,
                "allocated_state_mb": round(alloc_bytes / (1024.0 * 1024.0), 2),
                "active_state_mb": round(active_bytes / (1024.0 * 1024.0), 2),
                "decode_tok_per_s": round(1000.0 / max(1e-6, dec_ms), 2),
                "allocated_bytes": alloc_bytes,
                "active_bytes": active_bytes,
            }
        )

    tail = points[len(points) // 2 :]
    alloc_slope = _slope([p["tokens"] for p in tail], [p["allocated_bytes"] for p in tail])
    active_slope = _slope([p["tokens"] for p in tail], [p["active_bytes"] for p in tail])
    primary_slope = active_slope if args.pool_mb <= 0.0 else alloc_slope
    print(
        json.dumps(
            {
                "pool_mb": args.pool_mb,
                "marginal_bytes_per_tok": round(primary_slope, 4),
                "marginal_active_bytes_per_tok": round(active_slope, 4),
                "marginal_allocated_bytes_per_tok": round(alloc_slope, 4),
                "points": points,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3.5-9B-DeltaSoftmax constant-memory inference & profiler")
    parser.add_argument("--mode", choices=("smoke", "generate", "profile-262k"), default="smoke")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--erasure-model", type=str, default="pgg3/Qwen3.5-9B-DeltaSoftmax")
    parser.add_argument("--pool-mb", type=float, default=2048.0, help="Attention state cap in MB (<=0 for Unlimited)")
    parser.add_argument("--kv-dtype", choices=("bf16", "fp16", "fp8"), default="bf16")
    parser.add_argument("--quant-mode", choices=("none", "int8", "fp8", "int4"), default="none")
    parser.add_argument("--device", type=str, default=_default_device())
    parser.add_argument("--prompt", type=str, default="Explain why append-only KV caches struggle on multi-step edits.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--lengths", type=str, default="4096,16384,32768,65536,131072,196608,262144")
    args = parser.parse_args()

    if args.mode == "smoke":
        run_smoke(args.device, quant_mode=args.quant_mode)
    elif args.mode == "generate":
        run_generate(args)
    else:
        run_profile_262k(args)


if __name__ == "__main__":
    main()
