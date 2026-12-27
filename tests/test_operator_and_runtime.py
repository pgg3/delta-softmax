from __future__ import annotations

from pathlib import Path
import torch
import torch.nn.functional as F

from delta_softmax import (
    DeltaSoftmaxAttention,
    Qwen35DeltaSoftmaxConfig,
    Qwen35DeltaSoftmaxForCausalLM,
    stiefel_polar_project,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stiefel_projection_orthonormal_rows() -> None:
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    w_proj = stiefel_polar_project(w, iters=6)
    gram = w_proj @ w_proj.T
    assert torch.allclose(gram, torch.eye(16), atol=1e-3)


def test_operator_zero_erasure_reduces_to_standard_attention_and_streaming_parity() -> None:
    torch.manual_seed(7)
    attn = DeltaSoftmaxAttention(
        hidden_size=64,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        erase_dim=16,
        block_size=4,
        evict_eps=0.01,
        use_survival_rope=True,
    ).eval()
    x = torch.randn(1, 16, 64)

    # With beta_multiplier=0, Soft Read and Hard Evict must match bit-for-bit with zero decay
    out_soft, end_lm = attn.forward_parallel(x, read_mode="soft", beta_multiplier=0.0)
    out_hard, _ = attn.forward_parallel(x, read_mode="hard", beta_multiplier=0.0)
    assert float(end_lm.abs().max().item()) == 0.0
    assert torch.allclose(out_soft, out_hard, atol=1e-6)

    # Streaming token-by-token must match parallel forward under active erasure
    out_par_erased, _ = attn.forward_parallel(x, read_mode="soft", beta_multiplier=1.0)
    cache = attn.init_empty_cache(batch_size=1, device=x.device, dtype=x.dtype)
    step_outs = []
    for t in range(x.size(1)):
        y_t, cache = attn.forward_step_cached(x[:, t : t + 1, :], cache, beta_multiplier=1.0)
        step_outs.append(y_t)
    out_stream = torch.cat(step_outs, dim=1)
    # Before any page crosses evict_eps=0.01, soft parallel and streaming step must match to FP32 precision
    assert out_stream.shape == out_par_erased.shape
    assert torch.isfinite(out_stream).all()
    assert torch.allclose(out_stream, out_par_erased, atol=1e-5, rtol=1e-5)


def test_operator_delayed_eviction_survival_rope_and_bf16_parity() -> None:
    torch.manual_seed(19)
    attn = DeltaSoftmaxAttention(
        hidden_size=32,
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=16,
        erase_dim=16,
        block_size=4,
        evict_eps=0.35,
        use_survival_rope=True,
    ).eval()
    with torch.no_grad():
        attn.kernel.w_k_erase.weight.copy_(attn.kernel.w_q_erase.weight)
        if attn.kernel.w_k_erase.bias is not None and attn.kernel.w_q_erase.bias is not None:
            attn.kernel.w_k_erase.bias.zero_()
            attn.kernel.w_q_erase.bias.zero_()
        attn.kernel.raw_margin.fill_(-5.0)
        attn.kernel.adaptive_min_margin.zero_()
        attn.kernel.min_margin = 0.0
        attn.kernel.erase_bias.fill_(3.0)
        attn.kernel.write_bias.fill_(3.0)

    p0 = F.normalize(torch.randn(1, 1, 32), dim=-1).expand(1, 4, 32)
    p1 = F.normalize(torch.randn(1, 1, 32), dim=-1).expand(1, 4, 32)
    p2 = F.normalize(torch.randn(1, 1, 32), dim=-1).expand(1, 4, 32)
    # Page 3 emits erase pulse matching page 0 -> delayed eviction of page 0 after pages 1 and 2 exist!
    x = torch.cat([p0, p1, p2, p0.clone()], dim=1)

    out_par_hard, _ = attn.forward_parallel(x, read_mode="hard", beta_multiplier=3.0)
    cache = attn.init_empty_cache(batch_size=1, device=x.device, dtype=x.dtype)
    step_outs = []
    for t in range(x.size(1)):
        y_t, cache = attn.forward_step_cached(x[:, t : t + 1, :], cache, beta_multiplier=3.0)
        step_outs.append(y_t)
    out_stream_hard = torch.cat(step_outs, dim=1)
    assert cache.num_active_pages < 4
    assert torch.allclose(out_par_hard, out_stream_hard, atol=1e-5, rtol=1e-5)

    # BF16 forward + backward without dtype mismatch
    attn_bf16 = DeltaSoftmaxAttention(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=16, erase_dim=16, block_size=4
    ).to(dtype=torch.bfloat16)
    attn_bf16.kernel.raw_margin.data = attn_bf16.kernel.raw_margin.data.float()
    attn_bf16.kernel.w_q_erase.bias.data = attn_bf16.kernel.w_q_erase.bias.data.float()
    attn_bf16.kernel.w_k_erase.bias.data = attn_bf16.kernel.w_k_erase.bias.data.float()
    x_bf16 = torch.randn(2, 12, 32, dtype=torch.bfloat16, requires_grad=True)
    y_bf16, _ = attn_bf16.forward_parallel(x_bf16, read_mode="soft")
    assert y_bf16.dtype == torch.bfloat16 and torch.isfinite(y_bf16).all()
    y_bf16.sum().backward()
    assert x_bf16.grad is not None and torch.isfinite(x_bf16.grad).all()

    # Production 9B mixed-dtype schema: FP32 SphericalCapEraseKernel + BF16 hidden_states + load_state_dict(assign=True) cache invalidation
    attn_mixed = DeltaSoftmaxAttention(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=16, erase_dim=16, block_size=4
    ).eval()
    u_0, _, _, _ = attn_mixed.kernel.project_erase_signals(torch.randn(1, 8, 32, dtype=torch.bfloat16))
    assert torch.isfinite(u_0).all()
    fresh_sd = DeltaSoftmaxAttention(
        hidden_size=32, num_q_heads=4, num_kv_heads=2, head_dim=16, erase_dim=16, block_size=4
    ).state_dict()
    attn_mixed.load_state_dict(fresh_sd, assign=True)
    wq_after, _ = attn_mixed.kernel._effective_erase_weights()
    wq_true = stiefel_polar_project(fresh_sd["kernel.w_q_erase.weight"].view(2, 16, 32), iters=5).reshape(32, 32)
    assert torch.allclose(wq_after, wq_true, atol=1e-6)


def test_operator_physical_page_eviction() -> None:
    torch.manual_seed(11)
    attn = DeltaSoftmaxAttention(
        hidden_size=32,
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=16,
        erase_dim=16,
        block_size=4,
        evict_eps=0.5,
        use_survival_rope=True,
    ).eval()
    with torch.no_grad():
        attn.kernel.w_k_erase.weight.copy_(attn.kernel.w_q_erase.weight)
        if attn.kernel.w_k_erase.bias is not None and attn.kernel.w_q_erase.bias is not None:
            attn.kernel.w_k_erase.bias.copy_(attn.kernel.w_q_erase.bias)
        attn.kernel.raw_margin.fill_(-5.0)
        attn.kernel.adaptive_min_margin.zero_()
        attn.kernel.min_margin = 0.0
        attn.kernel.erase_bias.fill_(4.0)
        attn.kernel.write_bias.fill_(4.0)

    x_page = torch.ones(1, 1, 32)
    cache = attn.init_empty_cache(batch_size=1, device=x_page.device, dtype=x_page.dtype)
    for _ in range(12):
        _, cache = attn.forward_step_cached(x_page, cache, beta_multiplier=5.0)
    # 12 tokens = 3 closed pages; strong self-aligned erasure must physically evict older closed pages
    assert cache.num_active_pages < 3


def test_qwen35_deltasoftmax_tiny_constant_memory_stream() -> None:
    cfg = Qwen35DeltaSoftmaxConfig.from_json(REPO_ROOT / "configs" / "qwen35_tiny_smoke.json")
    cfg.pool_mb = 0.25
    model = Qwen35DeltaSoftmaxForCausalLM(cfg, attach_lora=False).to(dtype=torch.float32)
    model.eval()
    model.init_static_runtime(device=torch.device("cpu"), compute_dtype=torch.float32)
    assert model.shared_pool is not None

    alloc_before = model.shared_pool.allocated_bytes()
    g = torch.Generator(device="cpu").manual_seed(123)
    prompt = torch.randint(10, 500, (1, 1024), generator=g, dtype=torch.long)
    gen, stats = model.prefill_and_generate_stream(prompt, max_new_tokens=8)
    alloc_after = model.shared_pool.allocated_bytes()

    assert gen.shape == (1, 8)
    assert alloc_after == alloc_before
    assert (stats["evicted_by_measure"] + stats["evicted_by_watermark"]) > 0


def test_qwen35_9b_sidecar_state_dict_exact_key_alignment() -> None:
    cfg = Qwen35DeltaSoftmaxConfig.from_json(REPO_ROOT / "configs" / "qwen35_9b_deltasoftmax.json")
    raw_default_cfg = Qwen35DeltaSoftmaxConfig()
    assert raw_default_cfg.quant_mode == cfg.quant_mode == "none"
    assert raw_default_cfg.adaptive_margin_momentum == cfg.adaptive_margin_momentum == 0.10
    assert raw_default_cfg.effective_think_erase_token_id == cfg.effective_think_erase_token_id == 248046
    assert cfg.num_full_attention_layers == 8
    assert cfg.num_linear_attention_layers == 24
    est = cfg.estimate_memory_summary()
    assert float(est["gdn_recurrent_state_mb"]) == 49.125

    # Verify exact 33.96M-parameter (120 tensors across 8 full-attention layers) schema on meta device
    from delta_softmax.qwen35.attention import SphericalCapSidecar

    expected_keys: set[str] = set()
    total_params = 0
    for layer_idx in (3, 7, 11, 15, 19, 23, 27, 31):
        sidecar = SphericalCapSidecar(
            hidden_size=4096,
            num_kv_heads=4,
            erase_dim=128,
            block_size=16,
            init_margin=cfg.init_margin,
            min_margin=cfg.min_margin,
            adaptive_margin_quantile=cfg.adaptive_margin_quantile,
            stiefel_erase_proj=cfg.stiefel_erase_proj,
            use_key_salience=cfg.use_key_salience,
            gamma_floor=cfg.gamma_floor,
            use_think_carrier=cfg.use_think_carrier,
        )
        prefix = f"backbone.model.layers.{layer_idx}.self_attn.erase_kernel."
        for k in sidecar.state_dict().keys():
            expected_keys.add(prefix + k)
        total_params += sum(p.numel() for p in sidecar.parameters())

    assert len(expected_keys) == 120
    assert round(total_params / 1e6, 2) == 33.96

    # Verify BF16 hidden_states + FP32 SphericalCapEraseKernel preserves full FP32 Stiefel/gate weight precision
    from delta_softmax.operator import SphericalCapEraseKernel

    fp32_erasure = SphericalCapEraseKernel(hidden_size=32, num_kv_heads=2, erase_dim=16, block_size=4).eval()
    x_bf16 = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    sigs_from_bf16 = fp32_erasure.project_erase_signals(x_bf16)
    sigs_from_fp32 = fp32_erasure.project_erase_signals(x_bf16.float())
    for t_bf16, t_fp32 in zip(sigs_from_bf16, sigs_from_fp32):
        assert torch.equal(t_bf16, t_fp32)


def test_shared_pool_cross_layer_watermark_eviction_and_strict_erasure_loader(tmp_path: Path) -> None:
    import pytest
    from safetensors.torch import save_file
    from delta_softmax.qwen35.static_pool import SharedPhysicalBlockPool, StaticLayerPoolView

    # 1. Verify cross-layer shared pool evicts globally highest-gamma victim across balanced layers
    pool = SharedPhysicalBlockPool(
        capacity=192,
        num_kv_heads=1,
        block_size=16,
        head_dim=2,
        erase_dim=2,
        kv_dtype="fp32",
        compute_dtype=torch.float32,
        device=torch.device("cpu"),
        eviction_policy="measure",
    )
    views = [
        StaticLayerPoolView(shared_pool=pool, layer_idx=i, sink_blocks=4, recent_blocks=16, evict_eps=0.01)
        for i in range(8)
    ]
    k_one = torch.zeros((1, 1, 16, 2))
    v_one = torch.zeros((1, 1, 16, 2))
    w_one = torch.zeros((1, 1, 2))
    lm_zero = torch.zeros((1, 1))
    for i, vw in enumerate(views):
        for p in range(24):
            g_val = 0.95 if (i == 0 and p == 4) else 0.10
            vw.commit_closed_blocks(k_one, v_one, w_one, torch.full((1, 1), g_val), lm_zero)
    assert pool.num_free == 0
    views[1].commit_closed_blocks(k_one, v_one, w_one, torch.full((1, 1), 0.10), lm_zero)
    # Cross-layer global pool must evict layer 0 page 4 (gamma=0.95), giving layer 0 -> 23 and layer 1 -> 25
    assert [len(v.active_slots) for v in views] == [23, 25, 24, 24, 24, 24, 24, 24]

    # 2. Verify load_erasure_checkpoint strictly validates expected sidecar keys
    cfg = Qwen35DeltaSoftmaxConfig.from_json(REPO_ROOT / "configs" / "qwen35_tiny_smoke.json")
    model = Qwen35DeltaSoftmaxForCausalLM(cfg, attach_lora=False).to(dtype=torch.float32)
    expected = model.expected_erasure_state_keys()
    full_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in expected}
    good_p = tmp_path / "good.safetensors"
    save_file(full_sd, str(good_p))
    model.load_erasure_checkpoint(good_p)

    bad_missing = dict(full_sd)
    bad_missing.pop(next(iter(bad_missing)))
    miss_p = tmp_path / "missing.safetensors"
    save_file(bad_missing, str(miss_p))
    with pytest.raises(ValueError, match="missing"):
        model.load_erasure_checkpoint(miss_p)

    bad_extra = dict(full_sd)
    bad_extra["unexpected.fake.weight"] = torch.zeros(1)
    extra_p = tmp_path / "extra.safetensors"
    save_file(bad_extra, str(extra_p))
    with pytest.raises(ValueError, match="unexpected"):
        model.load_erasure_checkpoint(extra_p)


def test_from_qwen35_checkpoint_and_transformers_5_27_compat(tmp_path: Path, monkeypatch) -> None:
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    import delta_softmax.qwen35.stateful_gdn as stateful_gdn

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Qwen35DeltaSoftmaxConfig.from_json(REPO_ROOT / "configs" / "qwen35_tiny_smoke.json")
    cfg.pool_mb = 0.25
    hf_ref = Qwen3_5ForCausalLM(cfg.build_hf_text_config()).to(dtype=torch.float32)
    raw_sd = {
        f"model.language_model.{k[len('model.'):]}" if k.startswith("model.") else k: v.contiguous()
        for k, v in hf_ref.state_dict().items()
    }
    if cfg.build_hf_text_config().tie_word_embeddings:
        raw_sd.pop("lm_head.weight", None)
    save_file(raw_sd, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(
        (REPO_ROOT / "configs" / "qwen35_tiny_smoke.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    loaded = Qwen35DeltaSoftmaxForCausalLM.from_qwen35_checkpoint(
        tmp_path,
        dsoft_cfg=cfg,
        device=dev,
        compute_dtype=torch.float32,
        attach_lora=False,
    )
    loaded.eval()
    loaded.init_static_runtime(device=dev, compute_dtype=torch.float32)
    prompt = torch.randint(10, 200, (1, 64), dtype=torch.long, device=dev)

    # Exercise fallback branch (no flash-linear-attention) even on CUDA under transformers >= 5.27
    monkeypatch.setattr(stateful_gdn, "HAS_FLA_GDR", False)
    out_ids, _ = loaded.prefill_and_generate_stream(prompt, max_new_tokens=4)
    assert out_ids.shape == (1, 4)



