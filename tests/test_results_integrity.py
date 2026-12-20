from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FORBIDDEN_PATH_RE = re.compile(
    r"(/(?:Users|home|root|data|mnt|tmp|private|dev/shm|var/folders)/[A-Za-z0-9_.-]+|[A-Za-z]:[/\\](?:Users|home|data)[/\\])"
)


def test_all_results_json_valid_and_path_sanitized() -> None:
    json_files = sorted(RESULTS_DIR.rglob("*.json"))
    assert json_files, "Expected verified JSON artifacts under results/"
    for path in json_files:
        raw = path.read_text(encoding="utf-8")
        json.loads(raw)
        match = FORBIDDEN_PATH_RE.search(raw)
        assert match is None, f"Unsanitized filesystem path {match.group(0)!r} in {path}"


def test_synthetic_k32_k128_k256_invariants() -> None:
    syn_dir = RESULTS_DIR / "exp1_synthetic"
    summary = json.loads((syn_dir / "synth_v4_clean_3seed_summary.json").read_text(encoding="utf-8"))
    posthoc = json.loads((syn_dir / "synth_v4_posthoc_diagnostics.json").read_text(encoding="utf-8"))
    assert int(posthoc["verified_checkpoints"]) == 93
    for k in (32, 128, 256):
        bk = summary[f"mqar_k{k}"]
        assert float(bk["transformer_pp"]["in_dist_acc"]["mean"]) >= 99.0
        assert float(bk["delta_softmax"]["in_dist_acc"]["mean"]) >= 99.0
        assert float(bk["delta_softmax"]["hard_evict_8x_acc"]["mean"]) >= 90.0
        for s in (42, 43, 44):
            sd = json.loads((syn_dir / f"seed_{s}" / f"mqar_k{k}.json").read_text(encoding="utf-8"))
            assert sd["results"]["delta_softmax"]["snapped"] is True


def test_345m_matched_backbone_complete() -> None:
    fw4k = RESULTS_DIR / "exp2b_matched_345m" / "fw4k"
    for ruler_dir in (
        "gated_deltanet_340M_ruler_soft",
        "gated_deltanet_h1_340M_ruler_soft",
        "transformer_340M_ruler_soft",
        "hybrid_340M_budget_probe_ruler_soft",
        "hybrid_340M_budget_probe_ruler_hard",
        "delta_softmax_340M_budget_probe_ruler_soft",
        "delta_softmax_340M_budget_probe_ruler_hard",
    ):
        summary = json.loads((fw4k / ruler_dir / "ruler_summary.json").read_text(encoding="utf-8"))
        assert set(summary["s_niah_avg"].keys()) == {"4096", "8192", "16384"}
        assert set(summary["mk_niah_1"].keys()) == {"2048", "4096", "8192"}


def test_125m_and_9b_core_summaries_present() -> None:
    exp2 = RESULTS_DIR / "exp2_granularity_125m"
    g2 = json.loads((exp2 / "granularity_summary.json").read_text(encoding="utf-8"))
    assert len(g2["rows"]) >= 5
    for fname in (
        "eval_transformer_125M.json",
        "eval_gated_deltanet_125M.json",
        "eval_gated_deltanet_h1_125M.json",
        "eval_delta_softmax_125M_b1_budget_probe.json",
        "eval_delta_softmax_125M_budget_probe.json",
        "eval_hybrid_125M_budget_probe.json",
    ):
        obj = json.loads((exp2 / fname).read_text(encoding="utf-8"))
        assert obj["settings"]["input_sha256"] == "40f90ac90f796912495c35e4d43cd089d095398cb492862a5d13531fcd01be4e"
        assert obj["points"][0]["sequences"] == 512
        assert obj["points"][0]["predicted_tokens"] == 2096640
    fw4k = RESULTS_DIR / "exp2b_matched_345m" / "fw4k"
    for mname in (
        "transformer_340M",
        "gated_deltanet_340M",
        "gated_deltanet_h1_340M",
        "delta_softmax_340M_budget_probe",
        "hybrid_340M_budget_probe",
    ):
        fw_obj = json.loads((fw4k / f"{mname}_eval_ext_4k.json").read_text(encoding="utf-8"))
        assert fw_obj["settings"]["input_sha256"] == "3bf067c2d78eb3df8fc5374cb25952f07af4d1b122e2555a29ebda19a14c30c1"
        assert fw_obj["points"][0]["sequences"] == 512
        assert fw_obj["points"][0]["predicted_tokens"] == 2096640
        for pg_len in (4096, 16384):
            pg_obj = json.loads((fw4k / f"{mname}_pg19_test_{pg_len}.json").read_text(encoding="utf-8"))
            assert pg_obj["settings"]["input_sha256"] == "67c7bf331781535a13a707d657698deabdebbb36a64eacaf88d4663d8b615d58"
            assert pg_obj["points"][0]["sequences"] == 100
            assert pg_obj["points"][0]["predicted_tokens"] == 11128239
    for mname in ("delta_softmax_340M_budget_probe", "hybrid_340M_budget_probe"):
        for pg_len in (4096, 16384):
            pg_main = json.loads((fw4k / f"{mname}_pg19_test_{pg_len}.json").read_text(encoding="utf-8"))
            assert pg_main["settings"].get("use_survival_rope") is True
        wr_obj = json.loads((fw4k / f"{mname}_pg19_test_16384_wall_rope.json").read_text(encoding="utf-8"))
        assert wr_obj["settings"]["input_sha256"] == "67c7bf331781535a13a707d657698deabdebbb36a64eacaf88d4663d8b615d58"
        assert wr_obj["points"][0]["sequences"] == 100
    main_9b = RESULTS_DIR / "exp3_retrofit_9b" / "main"
    for task in ("gpqa_diamond", "hmmt25", "hmmt_nov25", "ifeval", "ifbench"):
        assert (main_9b / f"evalscope_ckv9b_unlim_{task}_report.json").is_file()
        assert (main_9b / f"evalscope_ckv9b_2048mb_{task}_report.json").is_file()
    ruler = json.loads((RESULTS_DIR / "exp3_retrofit_9b" / "ruler_summary.json").read_text(encoding="utf-8"))
    assert int(ruler["total_points"]) == 24
    assert int(ruler["limit_per_task"]) == 500
    gates = json.loads((main_9b / "gate_specialization_9b.json").read_text(encoding="utf-8"))
    assert len(gates["layers"]) == 8
    assert int(gates["num_prompts_evaluated"]) == 64


def test_standalone_build_paper_assets_default_dir(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_paper_assets.py"
    spec = importlib.util.spec_from_file_location("build_paper_assets", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fake_script = tmp_path / "standalone_clone" / "scripts" / "build_paper_assets.py"
    assert mod._default_paper_dir(fake_script) == (tmp_path / "standalone_clone" / "build" / "paper").resolve()


def test_build_paper_assets_bench_and_h1_guards(tmp_path: Path) -> None:
    import shutil

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_paper_assets.py"
    spec = importlib.util.spec_from_file_location("build_paper_assets", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bad_pro6000 = {
        "hardware": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "bsz": 8,
        "seq_len": 4096,
        "stats": {
            "last_step": 48,
            "true_steady_steps": 9,
            "compile": True,
            "oom_or_nan": False,
            "peak_memory_gib": 12.0,
            "ktps_per_rank": 999.9,
        },
    }
    assert mod._extract_verified_a800_bench(bad_pro6000) == (None, None)

    bad_short = {
        "hardware": "NVIDIA A800-SXM4-80GB",
        "bsz": 8,
        "seq_len": 4096,
        "stats": {
            "last_step": 8,
            "true_steady_steps": 2,
            "compile": False,
            "oom_or_nan": False,
            "peak_memory_gib": 12.0,
            "ktps_per_rank": 999.9,
        },
    }
    assert mod._extract_verified_a800_bench(bad_short) == (None, None)

    good_a800 = {
        "hardware": "NVIDIA A800-SXM4-80GB",
        "bsz": 8,
        "seq_len": 4096,
        "stats": {
            "last_step": 48,
            "true_steady_steps": 9,
            "compile": True,
            "oom_or_nan": False,
            "peak_memory_gib": 15.2,
            "ktps_per_rank": 195.4,
        },
    }
    assert mod._extract_verified_a800_bench(good_a800) == (15.2, 195.4)

    res_copy = tmp_path / "results"
    shutil.copytree(RESULTS_DIR / "exp2_granularity_125m", res_copy / "exp2_granularity_125m")
    exp2 = res_copy / "exp2_granularity_125m"
    if (exp2 / "gated_deltanet_h1_125M_single_gpu_4k.json").exists():
        (exp2 / "gated_deltanet_h1_125M_single_gpu_4k.json").unlink()
    shutil.copyfile(exp2 / "eval_gated_deltanet_125M.json", exp2 / "eval_gated_deltanet_h1_125M.json")
    out_t2 = tmp_path / "tab2.tex"
    mod.build_tab2_granularity_125m(res_copy, out_t2)
    assert "[TBD]" in out_t2.read_text(encoding="utf-8")

    bad_sha_eval = json.loads((exp2 / "eval_gated_deltanet_h1_125M.json").read_text(encoding="utf-8"))
    bad_sha_eval["settings"]["input_sha256"] = "0" * 64
    bad_sha_eval["points"][0]["sequences"] = 2
    bad_sha_eval["points"][0]["predicted_tokens"] = 8190
    (exp2 / "eval_gated_deltanet_h1_125M.json").write_text(json.dumps(bad_sha_eval), encoding="utf-8")
    (exp2 / "gated_deltanet_h1_125M_single_gpu_4k.json").write_text(json.dumps(good_a800), encoding="utf-8")
    mod.build_tab2_granularity_125m(res_copy, out_t2)
    assert "[TBD]" in out_t2.read_text(encoding="utf-8")

    win_eval = json.loads((exp2 / "eval_gated_deltanet_125M.json").read_text(encoding="utf-8"))
    win_eval["points"][0]["ppl"] = 17.50
    win_eval["points"][0]["nll"] = 2.862201
    (exp2 / "eval_gated_deltanet_h1_125M.json").write_text(json.dumps(win_eval), encoding="utf-8")
    mod.build_tab2_granularity_125m(res_copy, out_t2)
    rendered = out_t2.read_text(encoding="utf-8")
    assert "[TBD]" not in rendered
    assert r"Gated DeltaNet-H (3:1) & 139.0M & \textbf{17.50} & \textbf{0.953} & 25.0\% & \textbf{15.2} & \textbf{195.4}" in rendered
    assert r"\textbf{18.51/18.51}" not in rendered
    assert r"\textbf{16.0}" not in rendered
    assert r"\textbf{173.0}" not in rendered

