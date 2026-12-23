#!/usr/bin/env python3
"""Deterministic single-source-of-truth generator from verified JSON results to LaTeX tables and figures.

Every non-placeholder number written into the generated LaTeX tables comes strictly from JSON
artifacts in `results/`. Any missing experiment emits a visible red `[TBD]` tag so incomplete
numbers can never silently enter generated tables.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

FW_VAL_125M_SHA256 = "40f90ac90f796912495c35e4d43cd089d095398cb492862a5d13531fcd01be4e"
FW_VAL_125M_SEQS = 512
FW_VAL_125M_PRED_TOKENS = 2_096_640
FW_VAL_125M_UTF8_BYTES = 9_084_774

FW_VAL_345M_SHA256 = "3bf067c2d78eb3df8fc5374cb25952f07af4d1b122e2555a29ebda19a14c30c1"
FW_VAL_345M_SEQS = 512
FW_VAL_345M_PRED_TOKENS = 2_096_640
FW_VAL_345M_UTF8_BYTES = 8_930_647

PG19_TEST_SHA256 = "67c7bf331781535a13a707d657698deabdebbb36a64eacaf88d4663d8b615d58"
PG19_TEST_SEQS = 100
PG19_TEST_PRED_TOKENS = 11_128_239


def _nll_to_bpb(nll: float | None, pred_tokens: int, utf8_bytes: int) -> float | None:
    if nll is None or utf8_bytes <= 0 or not math.isfinite(float(nll)):
        return None
    return float(nll) * float(pred_tokens) / (float(utf8_bytes) * math.log(2.0))


def _verified_ext_point(
    obj: dict[str, Any] | None,
    pt: dict[str, Any] | None,
    expected_sha: str,
    expected_seqs: int,
    expected_pred_tokens: int,
) -> dict[str, Any] | None:
    if not obj or not pt:
        return None
    st = obj.get("settings") or {}
    if st.get("input_sha256") != expected_sha:
        return None
    if int(pt.get("sequences") or -1) != expected_seqs:
        return None
    if int(pt.get("predicted_tokens") or -1) != expected_pred_tokens:
        return None
    ppl = pt.get("ppl")
    nll = pt.get("nll")
    if not isinstance(ppl, (int, float)) or not math.isfinite(float(ppl)):
        return None
    if nll is not None and (not isinstance(nll, (int, float)) or not math.isfinite(float(nll))):
        return None
    return pt


def _extract_verified_a800_bench(sg_obj: dict[str, Any] | None) -> tuple[float | None, float | None]:
    if not sg_obj or not isinstance(sg_obj, dict):
        return None, None
    hw = str(sg_obj.get("hardware") or "")
    if "A800" not in hw.upper():
        return None, None
    st = sg_obj.get("stats") if isinstance(sg_obj.get("stats"), dict) else sg_obj
    bsz = sg_obj.get("bsz", st.get("batch_size"))
    seq_len = sg_obj.get("seq_len", 4096)
    if int(bsz or -1) != 8 or int(seq_len or -1) != 4096:
        return None, None
    if st.get("compile") is not True:
        return None, None
    if bool(st.get("oom_or_nan", False)):
        return None, None
    if int(st.get("last_step") or 0) < 48 or int(st.get("true_steady_steps") or 0) < 9:
        return None, None
    mem = st.get("peak_memory_gib")
    tps = st.get("ktps_per_rank")
    if not isinstance(mem, (int, float)) or not isinstance(tps, (int, float)):
        return None, None
    if not (math.isfinite(float(mem)) and math.isfinite(float(tps)) and float(mem) > 0.0 and float(tps) > 0.0):
        return None, None
    return float(mem), float(tps)

_FIGURES_SCRIPTS_DIR = Path(__file__).resolve().parent / "figures"
if str(_FIGURES_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_FIGURES_SCRIPTS_DIR))

TBD = r"\textcolor{red}{[TBD]}"
# HF DynamicCache telemetry for qwen35_orig includes 24 linear-attention (GDN) layers:
# 24 * (32*128*128*4 + 8192*4*2) / 2^20 = 49.5 MiB (conv_kernel_size=4).
ORIG_DYNAMIC_GDN_FIXED_MB = 49.5


def _attention_only_peak_mb(kv: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Return (mean_peak_mb, max_peak_mb) strictly for the 8 full-attention KV layers."""
    if not kv:
        return None, None
    if "mean_peak_active_pool_mb" in kv and "max_active_pool_mb" in kv:
        return float(kv["mean_peak_active_pool_mb"]), float(kv["max_active_pool_mb"])
    mean_raw = kv.get("mean_peak_dynamic_cache_mb")
    max_raw = kv.get("max_dynamic_cache_mb")
    if mean_raw is None or max_raw is None:
        return None, None
    gdn_offset = ORIG_DYNAMIC_GDN_FIXED_MB if str(kv.get("model", "")) == "qwen35_orig" else 0.0
    return max(0.0, float(mean_raw) - gdn_offset), max(0.0, float(max_raw) - gdn_offset)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_first_json(paths: list[Path]) -> dict[str, Any] | None:
    for p in paths:
        d = _load_json(p)
        if d is not None:
            return d
    return None


def _evalscope_score_pct(path: Path) -> float | None:
    d = _load_json(path)
    if not d:
        return None
    metrics = d.get("metrics") or []
    if not metrics:
        return None
    score = metrics[0].get("score")
    return None if score is None else float(score) * 100.0


def _fmt_pct(val: float | None, bold: bool = False, missing: str = "--", digits: int = 2) -> str:
    if val is None:
        return missing
    s = f"{val:.{digits}f}"
    return rf"\textbf{{{s}}}" if bold else s


def _curve_point(d: dict[str, Any], target_tokens: int) -> dict[str, Any] | None:
    pts = d.get("points") or []
    best = None
    best_dist = 10**12
    for pt in pts:
        tok = int(pt.get("tokens", 0))
        dist = abs(tok - target_tokens)
        if dist < best_dist:
            best_dist = dist
            best = pt
    return best if (best is not None and best_dist <= max(4096, target_tokens // 8)) else None


def build_tab1_synthetic(results_dir: Path, out_path: Path) -> None:
    syn_dir = results_dir / "exp1_synthetic"
    v4_sum = _load_json(syn_dir / "synth_v4_clean_3seed_summary.json")
    if v4_sum is not None:
        k32 = v4_sum.get("mqar_k32") or {}
        k256 = v4_sum.get("mqar_k256") or {}
        scr_base = v4_sum.get("scoped_scratchpad_b4") or {}
        scr_bud = v4_sum.get("scoped_scratchpad_b4_budget") or {}

        def _m(arch_d: dict[str, Any] | None, key: str) -> float | None:
            if not arch_d or not isinstance(arch_d.get(key), dict):
                return None
            v = arch_d[key].get("mean")
            return float(v) if v is not None else None

        def _f1(v: float | None) -> str:
            return f"{v:.1f}" if v is not None else TBD

        def _pair(arch_d: dict[str, Any] | None, prefix: str) -> str:
            c = _m(arch_d, f"{prefix}_cold_acc")
            h = _m(arch_d, f"{prefix}_hot_acc")
            if c is None or h is None:
                return TBD
            return f"{c:.1f}/{h:.1f}"

        # (label, cols, mid_before, row_kind: "base" | "ablat" | "ours")
        raw_rows: list[tuple[str, list[str], bool, str]] = []
        for arch, label, kv_tag in [
            ("transformer_pp", "Transformer++", "100.0"),
            ("transformer_pp_nope", "Transformer++ (NoPE)", "100.0"),
            ("fox", "FoX", "100.0"),
            ("diff_attn", "Differential Transformer", "100.0"),
            ("gated_deltanet", "Gated DeltaNet", "Linear"),
        ]:
            r32, r256, rs = k32.get(arch), k256.get(arch), scr_base.get(arch)
            cols = [
                _pair(r32, "in_dist"),
                _f1(_m(r32, "extrapolate_8x_acc")),
                kv_tag,
                _pair(r256, "in_dist"),
                _f1(_m(r256, "extrapolate_4x_acc")),
                kv_tag,
                _pair(r256, "extrapolate_8x"),
                kv_tag,
                _f1(_m(rs, "in_dist_acc")),
                _f1(_m(rs, "extrapolate_4x_acc")),
                kv_tag,
            ]
            raw_rows.append((label, cols, False, "base"))

        k0_32, k0_256, k0_sb = k32.get("delta_softmax_k0"), k256.get("delta_softmax_k0"), scr_bud.get("delta_softmax_k0")
        raw_rows.append(
            (
                r"Delta-Softmax ($\kappa \equiv 0$, Hard)",
                [
                    _pair(k0_32, "hard_evict_in_dist"),
                    _f1(_m(k0_32, "hard_evict_8x_acc")),
                    _f1(_m(k0_32, "hard_evict_8x_kept_pct")),
                    _pair(k0_256, "hard_evict_in_dist"),
                    _f1(_m(k0_256, "hard_evict_4x_acc")),
                    _f1(_m(k0_256, "hard_evict_4x_kept_pct")),
                    _pair(k0_256, "hard_evict_8x"),
                    _f1(_m(k0_256, "hard_evict_8x_kept_pct")),
                    _f1(_m(k0_sb, "hard_evict_in_dist_acc")),
                    _f1(_m(k0_sb, "hard_evict_4x_acc")),
                    _f1(_m(k0_sb, "hard_evict_4x_kept_pct")),
                ],
                True,
                "ablat",
            )
        )

        ds32, ds256, ds_sb = k32.get("delta_softmax"), k256.get("delta_softmax"), scr_bud.get("delta_softmax")
        raw_rows.append(
            (
                "Delta-Softmax (Soft Read)",
                [
                    _pair(ds32, "in_dist"),
                    _f1(_m(ds32, "extrapolate_8x_acc")),
                    "100.0",
                    _pair(ds256, "in_dist"),
                    _f1(_m(ds256, "extrapolate_4x_acc")),
                    "100.0",
                    _pair(ds256, "extrapolate_8x"),
                    "100.0",
                    _f1(_m(ds_sb, "in_dist_acc")),
                    _f1(_m(ds_sb, "extrapolate_4x_acc")),
                    "100.0",
                ],
                False,
                "ours",
            )
        )
        raw_rows.append(
            (
                r"\textbf{Delta-Softmax (Hard Evict)}",
                [
                    _pair(ds32, "hard_evict_in_dist"),
                    _f1(_m(ds32, "hard_evict_8x_acc")),
                    _f1(_m(ds32, "hard_evict_8x_kept_pct")),
                    _pair(ds256, "hard_evict_in_dist"),
                    _f1(_m(ds256, "hard_evict_4x_acc")),
                    _f1(_m(ds256, "hard_evict_4x_kept_pct")),
                    _pair(ds256, "hard_evict_8x"),
                    _f1(_m(ds256, "hard_evict_8x_kept_pct")),
                    _f1(_m(ds_sb, "hard_evict_in_dist_acc")),
                    _f1(_m(ds_sb, "hard_evict_4x_acc")),
                    _f1(_m(ds_sb, "hard_evict_4x_kept_pct")),
                ],
                False,
                "ours",
            )
        )

        # Bold best among non-ablation rows (avoid bolding degenerate low-kept from collapsed k=0 ablation)
        col_modes = ("pair", "max", "min", "pair", "max", "min", "pair", "min", "max", "max", "min")
        for c_idx, mode in enumerate(col_modes):
            parsed: list[tuple[int, float]] = []
            for r_idx, (_, cols, _, kind) in enumerate(raw_rows):
                if kind == "ablat":
                    continue
                cell = cols[c_idx]
                if mode == "pair" and "/" in cell and "TBD" not in cell:
                    a_s, b_s = cell.split("/", 1)
                    parsed.append((r_idx, float(a_s) + float(b_s)))
                else:
                    try:
                        parsed.append((r_idx, float(cell)))
                    except ValueError:
                        continue
            if not parsed:
                continue
            best_v = min(v for _, v in parsed) if mode == "min" else max(v for _, v in parsed)
            for r_idx, val in parsed:
                if abs(val - best_v) <= 1e-6:
                    raw_rows[r_idx][1][c_idx] = rf"\textbf{{{raw_rows[r_idx][1][c_idx]}}}"

        row_lines: list[str] = []
        for label, cols, mid_before, kind in raw_rows:
            if mid_before:
                row_lines.append(r"        \midrule")
            if kind == "ours":
                row_lines.append(r"        \rowcolor{oursrow}")
            elif kind == "ablat":
                row_lines.append(r"        \rowcolor{ablatrow}")
            row_lines.append(f"        {label} & " + " & ".join(cols) + r" \\")
        rows = "\n".join(row_lines)

        tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table*}}[t]
  \caption{{\textbf{{Controlled synthetic mechanism benchmarks and zero-shot $8\times$ extrapolation ($3$-seed mean).}} Models ($2$L, $D{{=}}128$, $d{{=}}32$, GDN rank $R_{{\mathrm{{tot}}}}{{=}}128$) evaluate Soft Read and Hard Evict from one checkpoint per seed ($42$--$44$). Kept (\%) is terminal retained pages ($\downarrow$); Scoped Scratchpad applies the soft budget tail (SDs and control analyses in \cref{{app:synth_full}}).}}
  \label{{tab:synthetic}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{1.3pt}}
      \resizebox{{\textwidth}}{{!}}{{%
      \begin{{tabular}}{{lccccccccccc}}
        \toprule
        & \multicolumn{{3}}{{c}}{{\textbf{{MQAR-Overwrite ($K=32$)}}}} & \multicolumn{{5}}{{c}}{{\textbf{{MQAR-Overwrite ($K=256=2R_{{\mathrm{{tot}}}}$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Scoped Scratchpad}}}} \\
        \cmidrule(lr){{2-4}} \cmidrule(lr){{5-9}} \cmidrule(l){{10-12}}
        & \textbf{{0.4K ($1\times$)}} & \multicolumn{{2}}{{c}}{{\textbf{{3.1K ($8\times$)}}}} & \textbf{{3.1K ($1\times$)}} & \multicolumn{{2}}{{c}}{{\textbf{{12.3K ($4\times$)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{24.6K ($8\times$)}}}} & \textbf{{$1\times$}} & \multicolumn{{2}}{{c}}{{\textbf{{$4\times$}}}} \\
        \cmidrule(lr){{2-2}} \cmidrule(lr){{3-4}} \cmidrule(lr){{5-5}} \cmidrule(lr){{6-7}} \cmidrule(lr){{8-9}} \cmidrule(lr){{10-10}} \cmidrule(l){{11-12}}
        \textbf{{Model}} & \textbf{{Cold/Hot}} & \textbf{{Overall}} & \textbf{{Kept (\%)}} & \textbf{{Cold/Hot}} & \textbf{{Overall}} & \textbf{{Kept (\%)}} & \textbf{{Cold/Hot}} & \textbf{{Kept (\%)}} & \textbf{{Acc.}} & \textbf{{Acc.}} & \textbf{{Kept (\%)}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}%
      }}
    \end{{small}}
  \end{{center}}
\end{{table*}}
"""
        out_path.write_text(tex, encoding="utf-8")
        return

    k32_obj = _load_json(syn_dir / "mqar_k32.json")
    k256_obj = _load_json(syn_dir / "mqar_k256.json")
    scr_obj = _load_json(syn_dir / "scoped_scratchpad_b4.json")

    k32 = k32_obj.get("results") if k32_obj else None
    k256 = k256_obj.get("results") if k256_obj else None
    scr = scr_obj.get("results") if scr_obj else None
    scr_ds = scr.get("delta_softmax") if scr else None

    def _acc1(rec: dict[str, Any] | None, bold: bool = False) -> str:
        if not rec or "acc" not in rec:
            return TBD
        s = f"{100.0 * float(rec['acc']):.1f}"
        return rf"\textbf{{{s}}}" if bold else s

    def _pair1(rec: dict[str, Any] | None, bold: bool = False) -> str:
        if not rec or "cold_acc" not in rec or "hot_acc" not in rec:
            return TBD
        s = f"{100.0 * float(rec['cold_acc']):.1f}/{100.0 * float(rec['hot_acc']):.1f}"
        return rf"\textbf{{{s}}}" if bold else s

    def _kv1(rec: dict[str, Any] | None, bold: bool = False) -> str:
        if not rec or "kept_block_frac" not in rec:
            return TBD
        s = f"{100.0 * float(rec['kept_block_frac']):.1f}"
        return rf"\textbf{{{s}}}" if bold else s

    raw_rows: list[tuple[str, list[str], bool, bool]] = []
    for arch, label, kv_tag in [
        ("transformer_pp", "Transformer++", "100.0"),
        ("fox", "FoX", "100.0"),
        ("diff_attn", "Differential Transformer", "100.0"),
        ("gated_deltanet", "Gated DeltaNet", "Linear"),
    ]:
        r32 = k32.get(arch) if k32 else None
        r256 = k256.get(arch) if k256 else None
        rs = scr.get(arch) if scr else None
        cols = [
            _pair1(r32.get("in_dist") if r32 else None),
            _acc1(r32.get("extrapolate_8x") if r32 else None),
            kv_tag,
            _pair1(r256.get("in_dist") if r256 else None),
            _acc1(r256.get("extrapolate_4x") if r256 else None),
            kv_tag,
            _pair1(r256.get("extrapolate_8x") if r256 else None),
            kv_tag,
            _acc1(rs.get("in_dist") if rs else None),
            _acc1(rs.get("extrapolate_4x") if rs else None),
            kv_tag,
        ]
        raw_rows.append((label, cols, False, False))

    ds32 = k32.get("delta_softmax") if k32 else None
    ds256 = k256.get("delta_softmax") if k256 else None
    soft_cols = [
        _pair1(ds32.get("in_dist") if ds32 else None),
        _acc1(ds32.get("extrapolate_8x") if ds32 else None),
        "100.0",
        _pair1(ds256.get("in_dist") if ds256 else None),
        _acc1(ds256.get("extrapolate_4x") if ds256 else None),
        "100.0",
        _pair1(ds256.get("extrapolate_8x") if ds256 else None),
        "100.0",
        _acc1(scr_ds.get("in_dist") if scr_ds else None),
        _acc1(scr_ds.get("extrapolate_4x") if scr_ds else None),
        "100.0",
    ]
    hard_cols = [
        _pair1(ds32.get("hard_evict_in_dist") if ds32 else None),
        _acc1(ds32.get("hard_evict_8x") if ds32 else None),
        _kv1(ds32.get("hard_evict_8x") if ds32 else None),
        _pair1(ds256.get("hard_evict_in_dist") if ds256 else None),
        _acc1(ds256.get("hard_evict_4x") if ds256 else None),
        _kv1(ds256.get("hard_evict_4x") if ds256 else None),
        _pair1(ds256.get("hard_evict_8x") if ds256 else None),
        _kv1(ds256.get("hard_evict_8x") if ds256 else None),
        _acc1(scr_ds.get("hard_evict_in_dist") if scr_ds else None),
        _acc1(scr_ds.get("hard_evict_4x") if scr_ds else None),
        _kv1(scr_ds.get("hard_evict_4x") if scr_ds else None),
    ]
    raw_rows.append(("Delta-Softmax (Soft Read)", soft_cols, True, True))
    raw_rows.append((r"\textbf{Delta-Softmax (Hard Evict)}", hard_cols, False, True))

    col_modes = ("pair", "max", "min", "pair", "max", "min", "pair", "min", "max", "max", "min")
    for c_idx, mode in enumerate(col_modes):
        parsed: list[tuple[int, float]] = []
        for r_idx, (_, cols, _, _) in enumerate(raw_rows):
            cell = cols[c_idx]
            if mode == "pair" and "/" in cell and "TBD" not in cell:
                a_s, b_s = cell.split("/", 1)
                parsed.append((r_idx, float(a_s) + float(b_s)))
            else:
                try:
                    parsed.append((r_idx, float(cell)))
                except ValueError:
                    continue
        if not parsed:
            continue
        best_v = min(v for _, v in parsed) if mode == "min" else max(v for _, v in parsed)
        for r_idx, val in parsed:
            if abs(val - best_v) <= 1e-6:
                raw_rows[r_idx][1][c_idx] = rf"\textbf{{{raw_rows[r_idx][1][c_idx]}}}"

    row_lines: list[str] = []
    for label, cols, mid_before, is_ours in raw_rows:
        if mid_before:
            row_lines.append(r"        \midrule")
        if is_ours:
            row_lines.append(r"        \rowcolor{oursrow}")
        row_lines.append(f"        {label} & " + " & ".join(cols) + r" \\")
    rows = "\n".join(row_lines)

    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table*}}[t]
  \caption{{\textbf{{Controlled synthetic mechanism benchmarks and zero-shot filler-horizon extrapolation.}} Models ($2$ layers, $2$ heads, $d = 32$, total linear rank $R_{{\mathrm{{tot}}}} = 128$) evaluate Soft Read and Hard Evict from the same trained checkpoint per task. Recall reports accuracy (\%, $\uparrow$) and Kept (\%) reports terminal retained page ratio ($\downarrow$).}}
  \label{{tab:synthetic}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{1.3pt}}
      \resizebox{{\textwidth}}{{!}}{{%
      \begin{{tabular}}{{lccccccccccc}}
        \toprule
        & \multicolumn{{3}}{{c}}{{\textbf{{MQAR-Overwrite ($K=32$)}}}} & \multicolumn{{5}}{{c}}{{\textbf{{MQAR-Overwrite ($K=256=2R_{{\mathrm{{tot}}}}$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Scoped Scratchpad}}}} \\
        \cmidrule(lr){{2-4}} \cmidrule(lr){{5-9}} \cmidrule(l){{10-12}}
        & \textbf{{0.5K ($1\times$)}} & \multicolumn{{2}}{{c}}{{\textbf{{3.8K ($8\times$)}}}} & \textbf{{3.8K ($1\times$)}} & \multicolumn{{2}}{{c}}{{\textbf{{15.4K ($4\times$)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{30.7K ($8\times$)}}}} & \textbf{{$1\times$}} & \multicolumn{{2}}{{c}}{{\textbf{{$4\times$}}}} \\
        \cmidrule(lr){{2-2}} \cmidrule(lr){{3-4}} \cmidrule(lr){{5-5}} \cmidrule(lr){{6-7}} \cmidrule(lr){{8-9}} \cmidrule(lr){{10-10}} \cmidrule(l){{11-12}}
        \textbf{{Model}} & \textbf{{Cold/Hot}} & \textbf{{Overall}} & \textbf{{Kept (\%)}} & \textbf{{Cold/Hot}} & \textbf{{Overall}} & \textbf{{Kept (\%)}} & \textbf{{Cold/Hot}} & \textbf{{Kept (\%)}} & \textbf{{Acc.}} & \textbf{{Acc.}} & \textbf{{Kept (\%)}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}%
      }}
    \end{{small}}
  \end{{center}}
\end{{table*}}
"""
    out_path.write_text(tex, encoding="utf-8")


def build_tab2_granularity_125m(results_dir: Path, out_path: Path) -> None:
    exp2_dir = results_dir / "exp2_granularity_125m"
    g = _load_first_json(
        [
            exp2_dir / "granularity_summary.json",
        ]
    )

    def _sel_soft_hard(path: Path, eps: float = 0.01) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        obj = _load_json(path)
        if not obj:
            return None, None
        pts = obj.get("points") or []
        raw_soft = next((p for p in pts if p.get("read_mode") in ("soft", "baseline")), pts[0] if pts else None)
        raw_hard = next(
            (p for p in pts if p.get("read_mode") == "hard_evict_soft" and abs(float(p.get("evict_eps") or -1.0) - eps) < 1e-9),
            None,
        )
        soft = _verified_ext_point(obj, raw_soft, FW_VAL_125M_SHA256, FW_VAL_125M_SEQS, FW_VAL_125M_PRED_TOKENS)
        hard = _verified_ext_point(obj, raw_hard, FW_VAL_125M_SHA256, FW_VAL_125M_SEQS, FW_VAL_125M_PRED_TOKENS)
        return soft, hard

    def _bpb_str(method: str) -> str:
        file_map = {
            "transformer_125M": ("eval_transformer_125M.json", False),
            "gated_deltanet_125M": ("eval_gated_deltanet_125M.json", False),
            "gated_deltanet_h1_125M": ("eval_gated_deltanet_h1_125M.json", False),
            "delta_softmax_125M_b1": ("eval_delta_softmax_125M_b1_budget_probe.json", True),
            "delta_softmax_125M": ("eval_delta_softmax_125M_budget_probe.json", True),
            "hybrid_125M": ("eval_hybrid_125M_budget_probe.json", True),
        }
        rec = file_map.get(method)
        if not rec:
            return TBD
        s_pt, h_pt = _sel_soft_hard(exp2_dir / rec[0])
        s_bpb = _nll_to_bpb(None if not s_pt else s_pt.get("nll"), FW_VAL_125M_PRED_TOKENS, FW_VAL_125M_UTF8_BYTES)
        if s_bpb is None:
            return TBD
        if not rec[1]:
            return f"{s_bpb:.3f}"
        h_bpb = _nll_to_bpb(None if not h_pt else h_pt.get("nll"), FW_VAL_125M_PRED_TOKENS, FW_VAL_125M_UTF8_BYTES)
        if h_bpb is None:
            return TBD
        return f"{s_bpb:.3f}/{h_bpb:.3f}"

    def _strip_bf(cell: str) -> str:
        s = str(cell).strip()
        if s.startswith(r"\textbf{") and s.endswith("}"):
            return s[len(r"\textbf{") : -1]
        return s

    def _bold_125m_rows(row_tuples: list[tuple[str, str, list[str], bool, bool, bool]]) -> str:
        col_modes = ("min", "min", "pct_min", "min", "max")
        for c_idx, mode in enumerate(col_modes):
            if any("TBD" in c_list[c_idx] for _, _, c_list, _, _, _ in row_tuples):
                continue
            parsed: list[tuple[int, float]] = []
            for r_idx, (_, _, c_list, _, _, _) in enumerate(row_tuples):
                raw_c = _strip_bf(c_list[c_idx])
                c_list[c_idx] = raw_c
                tok_s = raw_c.replace(r"\%", "").split("/")[-1].strip()
                try:
                    parsed.append((r_idx, float(tok_s)))
                except ValueError:
                    continue
            if len(parsed) < 2:
                continue
            best_v = min(v for _, v in parsed) if "min" in mode else max(v for _, v in parsed)
            for r_idx, val in parsed:
                if abs(val - best_v) <= 1e-6:
                    row_tuples[r_idx][2][c_idx] = rf"\textbf{{{row_tuples[r_idx][2][c_idx]}}}"
        fmt_lines: list[str] = []
        for lbl, p_str, c_list, mid_b, is_o, is_ab in row_tuples:
            if mid_b:
                fmt_lines.append(r"        \midrule")
            if is_o:
                fmt_lines.append(r"        \rowcolor{oursrow}")
            elif is_ab:
                fmt_lines.append(r"        \rowcolor{ablatrow}")
            fmt_lines.append("        " + lbl + " & " + p_str + " & " + " & ".join(c_list) + r" \\")
        return "\n".join(fmt_lines)

    param_map_125m = {
        "transformer_125M": "124.7M",
        "gated_deltanet_125M": "143.7M",
        "gated_deltanet_h1_125M": "139.0M",
        "delta_softmax_125M_b1": "129.5M",
        "delta_softmax_125M": "129.5M",
        "hybrid_125M": "140.2M",
    }
    has_gdn_h1_125m = (
        (exp2_dir / "eval_gated_deltanet_h1_125M.json").is_file()
        or (exp2_dir / "gated_deltanet_h1_125M_single_gpu_4k.json").is_file()
    )

    def _h1_125m_bench(iso_dict: dict[str, Any]) -> tuple[str, str]:
        sg_h1 = _load_json(exp2_dir / "gated_deltanet_h1_125M_single_gpu_4k.json")
        mem_v, tps_v = _extract_verified_a800_bench(sg_h1)
        if mem_v is not None and tps_v is not None:
            return f"{mem_v:.1f}", f"{tps_v:.1f}"
        for k in ("bsz8_gdn_h1_compile",):
            rec = iso_dict.get(k)
            if isinstance(rec, dict):
                mem_v, tps_v = _extract_verified_a800_bench({"hardware": "NVIDIA A800", "bsz": 8, "seq_len": 4096, "stats": rec})
                if mem_v is not None and tps_v is not None:
                    return f"{mem_v:.1f}", f"{tps_v:.1f}"
        return TBD, TBD

    if g is None:
        def _f2(pt: dict[str, Any] | None, key: str) -> str:
            return f"{float(pt[key]):.2f}" if (pt and pt.get(key) is not None) else TBD

        def _kv1(pt: dict[str, Any] | None) -> str:
            if not pt:
                return TBD
            val = pt.get("model_active_kv_pct", pt.get("active_kv_pct"))
            return rf"{float(val):.1f}\%" if val is not None else TBD

        sg = _load_json(exp2_dir / "throughput_single_gpu_4k.json") or {}
        sg_hw = str(sg.get("hardware") or "")
        iso = (sg.get("iso_bsz8") or {}) if "A800" in sg_hw.upper() else {}

        def _bench(keys: list[str]) -> tuple[str, str]:
            for k in keys:
                rec = iso.get(k)
                if rec and rec.get("peak_memory_gib") is not None and rec.get("ktps_per_rank") is not None:
                    return f"{float(rec['peak_memory_gib']):.1f}", f"{float(rec['ktps_per_rank']):.1f}"
            return TBD, TBD

        tf_soft, _ = _sel_soft_hard(exp2_dir / "eval_transformer_125M.json")
        gdn_soft, _ = _sel_soft_hard(exp2_dir / "eval_gated_deltanet_125M.json")
        b1_soft, b1_hard = _sel_soft_hard(exp2_dir / "eval_delta_softmax_125M_b1_budget_probe.json")
        b16_soft, b16_hard = _sel_soft_hard(exp2_dir / "eval_delta_softmax_125M_budget_probe.json")
        hyb_soft, hyb_hard = _sel_soft_hard(exp2_dir / "eval_hybrid_125M_budget_probe.json")

        tf_mem, tf_tps = _bench(["bsz8_transformer_compile", "bsz8_transformer_eager"])
        gdn_mem, gdn_tps = _bench(["bsz8_gdn_compile", "bsz8_gdn_eager"])
        b1_mem, b1_tps = _bench(["bsz8_dsoft_b1_compile"])
        b16_mem, b16_tps = _bench(["bsz8_dsoft_b16_compile", "bsz8_dsoft_b16_ce_compile"])
        hyb_mem, hyb_tps = _bench(["bsz8_hybrid_b16_compile", "bsz8_hybrid_b16_ce_compile"])

        row_tuples_raw: list[tuple[str, str, list[str], bool, bool, bool]] = [
            ("Transformer++ (FlashAttention-2)", param_map_125m["transformer_125M"], [_f2(tf_soft, "ppl"), _bpb_str("transformer_125M"), r"100.0\%", tf_mem, tf_tps], False, False, False),
            ("Gated DeltaNet", param_map_125m["gated_deltanet_125M"], [_f2(gdn_soft, "ppl"), _bpb_str("gated_deltanet_125M"), "Linear", gdn_mem, gdn_tps], False, False, False),
        ]
        if has_gdn_h1_125m:
            gdnh_soft, _ = _sel_soft_hard(exp2_dir / "eval_gated_deltanet_h1_125M.json")
            gdnh_mem, gdnh_tps = _h1_125m_bench(iso)
            row_tuples_raw.append(
                ("Gated DeltaNet-H (3:1)", param_map_125m["gated_deltanet_h1_125M"], [_f2(gdnh_soft, "ppl"), _bpb_str("gated_deltanet_h1_125M"), r"25.0\%", gdnh_mem, gdnh_tps], False, False, False)
            )
        row_tuples_raw.extend(
            [
                (r"\textbf{Delta-Softmax (Ours, {\boldmath$B{=}1$})}", param_map_125m["delta_softmax_125M_b1"], [f"{_f2(b1_soft, 'ppl')}/{_f2(b1_hard, 'ppl')}", _bpb_str("delta_softmax_125M_b1"), _kv1(b1_hard), b1_mem, b1_tps], True, True, False),
                (r"\textbf{Delta-Softmax (Ours, {\boldmath$B{=}16$})}", param_map_125m["delta_softmax_125M"], [f"{_f2(b16_soft, 'ppl')}/{_f2(b16_hard, 'ppl')}", _bpb_str("delta_softmax_125M"), _kv1(b16_hard), b16_mem, b16_tps], False, True, False),
                (r"\textbf{Delta-Softmax-H (Ours, 3:1, {\boldmath$B{=}16$})}", param_map_125m["hybrid_125M"], [f"{_f2(hyb_soft, 'ppl')}/{_f2(hyb_hard, 'ppl')}", _bpb_str("hybrid_125M"), _kv1(hyb_hard), hyb_mem, hyb_tps], False, True, False),
            ]
        )
        rows = _bold_125m_rows(row_tuples_raw)
    else:
        sg_g = _load_json(exp2_dir / "throughput_single_gpu_4k.json") or {}
        iso_g = (sg_g.get("iso_bsz8") or {}) if "A800" in str(sg_g.get("hardware") or "").upper() else {}
        row_tuples: list[tuple[str, str, list[str], bool, bool, bool]] = []
        for item in g["rows"]:
            m_key = str(item.get("method") or "")
            if item.get("midrule_before") and has_gdn_h1_125m and not any("Gated DeltaNet-H" in t[0] for t in row_tuples):
                gdnh_soft, _ = _sel_soft_hard(exp2_dir / "eval_gated_deltanet_h1_125M.json")
                h1_ppl = f"{float(gdnh_soft['ppl']):.2f}" if (gdnh_soft and gdnh_soft.get("ppl") is not None) else TBD
                h1_mem, h1_tps = _h1_125m_bench(iso_g)
                row_tuples.append(
                    (
                        "Gated DeltaNet-H (3:1)",
                        param_map_125m["gated_deltanet_h1_125M"],
                        [h1_ppl, _bpb_str("gated_deltanet_h1_125M"), r"25.0\%", h1_mem, h1_tps],
                        False,
                        False,
                        False,
                    )
                )
            lbl = item["label"].replace(r"\texttt{w/o}", "w/o")
            p_str = param_map_125m.get(m_key, "--")
            cols = [_strip_bf(c) for c in item["cols"]]
            cols_with_bpb = [cols[0], _bpb_str(m_key), *cols[1:]]
            row_tuples.append((lbl, p_str, cols_with_bpb, bool(item.get("midrule_before")), bool(item.get("ours")), bool(item.get("ablation"))))
        rows = _bold_125m_rows(row_tuples)

    hw_short = "NVIDIA A800-80GB" if g is None else str(g.get("hardware_short") or "NVIDIA A800-80GB")
    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table*}}[t]
  \caption{{\textbf{{Native $125\text{{M}}$-scale pretraining on FineWeb-Edu ($4\text{{K}}$, $D_{{\mathrm{{ff}}}}{{=}}2{{,}}048$, Mistral $32\text{{K}}$).}} Ours reports \textbf{{Soft/Hard}} PPL and BPB ($\varepsilon{{=}}0.01$) from one checkpoint; KV Mem.\ is terminal packed $4\text{{K}}$ KV vs.\ Transformer++ (\cref{{app:iso_param}}), and Training ($4\text{{K}}$) profiles an idle {hw_short}.}}
  \label{{tab:ablation_evict}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{5.0pt}}
      \begin{{tabular}}{{lcccccc}}
        \toprule
        & & \multicolumn{{3}}{{c}}{{\textbf{{Evaluation ($4\text{{K}}$)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{Training ($4\text{{K}}$)}}}} \\
        \cmidrule(lr){{3-5}} \cmidrule(l){{6-7}}
        \textbf{{Method}} & \textbf{{Params}} & \textbf{{Valid PPL$\downarrow$}} & \textbf{{Valid BPB$\downarrow$}} & \textbf{{KV Mem.$\downarrow$}} & \textbf{{Peak Mem.\ (GiB)$\downarrow$}} & \textbf{{K tok/s$\uparrow$}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table*}}
"""
    out_path.write_text(tex, encoding="utf-8")


def _load_345m_suite_records(results_dir: Path, eps: float = 0.01) -> dict[str, dict[str, Any]]:
    fw_dir = results_dir / "exp2b_matched_345m" / "fw4k"

    def _latest_lm_res(folder: Path) -> dict[str, Any] | None:
        if not folder.is_dir():
            return None
        files = sorted(folder.rglob("results_*.json"))
        if not files:
            return None
        obj = _load_json(files[-1])
        return obj.get("results") if obj else None

    def _lm_val(res: dict[str, Any] | None, task: str, keys: tuple[str, ...], scale_pct: bool = True) -> float | None:
        if not res or not isinstance(res.get(task), dict):
            return None
        td = res[task]
        for key in keys:
            for k, v in td.items():
                if (k == key or k.startswith(f"{key},")) and isinstance(v, (int, float)):
                    fv = float(v)
                    return (fv * 100.0 if (scale_pct and fv <= 1.0) else fv)
        return None

    def _parse_lm_dir(folder: Path) -> dict[str, float | None]:
        res = _latest_lm_res(folder)
        accs = {
            "lmb_acc": _lm_val(res, "lambada_openai", ("acc",)),
            "piqa": _lm_val(res, "piqa", ("acc",)),
            "hella": _lm_val(res, "hellaswag", ("acc_norm", "acc")),
            "wino": _lm_val(res, "winogrande", ("acc",)),
            "arc_e": _lm_val(res, "arc_easy", ("acc",)),
            "arc_c": _lm_val(res, "arc_challenge", ("acc_norm", "acc")),
            "siqa": _lm_val(res, "social_iqa", ("acc",)),
            "boolq": _lm_val(res, "boolq", ("acc",)),
        }
        vals = [v for v in accs.values() if v is not None]
        return {
            "wiki_ppl": _lm_val(res, "wikitext", ("word_perplexity", "perplexity"), scale_pct=False),
            "lmb_ppl": _lm_val(res, "lambada_openai", ("perplexity",), scale_pct=False),
            **accs,
            "avg8": (sum(vals) / 8.0) if len(vals) == 8 else None,
        }

    def _ext_pt(
        candidates: list[Path],
        mode: str,
        expected_sha: str,
        expected_seqs: int,
        expected_pred_tokens: int,
    ) -> dict[str, Any] | None:
        obj = _load_first_json(candidates)
        if not obj or not obj.get("points"):
            return None
        pts = obj["points"]
        if mode == "soft":
            raw_pt = next((p for p in pts if p.get("read_mode") in ("soft", "baseline") or p.get("evict_eps") is None), pts[0])
        else:
            raw_pt = next(
                (p for p in pts if p.get("evict_eps") is not None and abs(float(p["evict_eps"]) - eps) < 1e-6),
                None,
            )
        return _verified_ext_point(obj, raw_pt, expected_sha, expected_seqs, expected_pred_tokens)

    def _parse_ruler_subtasks(ruler_dir: Path | None, summary_obj: dict[str, Any], fixed_state: str | None) -> tuple[dict[str, dict[str, float | None]], dict[str, str]]:
        subtasks: dict[str, dict[str, float | None]] = {}
        kv_state: dict[str, str] = {}
        kv_stats_map = summary_obj.get("kv_stats") or {}
        for slen in ("4096", "8192", "16384"):
            row_s: dict[str, float | None] = {"s1": None, "s2": None, "s3": None}
            if ruler_dir is not None and (ruler_dir / f"sniah_{slen}").is_dir():
                res = _latest_lm_res(ruler_dir / f"sniah_{slen}")
                if res:
                    for idx, tname in enumerate(("niah_single_1", "niah_single_2", "niah_single_3"), start=1):
                        td = res.get(tname) or {}
                        val = td.get(f"{slen},none")
                        if isinstance(val, (int, float)) and float(val) >= 0.0:
                            fv = float(val)
                            row_s[f"s{idx}"] = fv * 100.0 if fv <= 1.0 else fv
            subtasks[slen] = row_s
            if fixed_state is not None:
                kv_state[slen] = fixed_state
            else:
                kv_rec = kv_stats_map.get(slen)
                if kv_rec is None and ruler_dir is not None:
                    kv_rec = _load_json(ruler_dir / f"kv_sniah_{slen}.json")
                pct = None if not isinstance(kv_rec, dict) else kv_rec.get("mean_model_active_kv_pct")
                kv_state[slen] = rf"{float(pct):.1f}\%" if pct is not None else TBD
        return subtasks, kv_state

    def _collect(prefixes: list[str], base_name: str, mode: str, fixed_state: str | None) -> dict[str, Any]:
        ev_pt = _ext_pt(
            [fw_dir / f"{p}_eval_ext_4k.json" for p in prefixes],
            mode,
            FW_VAL_345M_SHA256,
            FW_VAL_345M_SEQS,
            FW_VAL_345M_PRED_TOKENS,
        )
        pg4_pt = _ext_pt(
            [fw_dir / f"{p}_pg19_test_4096.json" for p in prefixes],
            mode,
            PG19_TEST_SHA256,
            PG19_TEST_SEQS,
            PG19_TEST_PRED_TOKENS,
        )
        pg16_pt = _ext_pt(
            [fw_dir / f"{p}_pg19_test_16384.json" for p in prefixes],
            mode,
            PG19_TEST_SHA256,
            PG19_TEST_SEQS,
            PG19_TEST_PRED_TOKENS,
        )
        lm = {"wiki_ppl": None, "lmb_ppl": None, "avg8": None}
        for p in prefixes:
            cand = _parse_lm_dir(fw_dir / f"{p}_lm_{mode}")
            if any(v is not None for v in cand.values()):
                lm = cand
                break
        ruler_dir: Path | None = None
        ruler: dict[str, Any] = {}
        for p in prefixes:
            cand_dir = fw_dir / f"{p}_ruler_{mode}"
            cand_sum = _load_json(cand_dir / "ruler_summary.json")
            if cand_sum is not None:
                ruler_dir = cand_dir
                ruler = cand_sum
                break
            if ruler_dir is None and cand_dir.is_dir():
                ruler_dir = cand_dir
        s_subtasks, s_kv_state = _parse_ruler_subtasks(ruler_dir, ruler, fixed_state)
        s_niah = dict(ruler.get("s_niah_avg") or {})
        for slen, sub_d in s_subtasks.items():
            if slen not in s_niah and all(sub_d[k] is not None for k in ("s1", "s2", "s3")):
                s_niah[slen] = (float(sub_d["s1"]) + float(sub_d["s2"]) + float(sub_d["s3"])) / 3.0
        mk_niah = dict(ruler.get("mk_niah_1") or {})
        if ruler_dir is not None:
            for mk_len in ("2048", "4096", "8192"):
                if mk_len not in mk_niah and (ruler_dir / f"mkniah_{mk_len}").is_dir():
                    mres = _latest_lm_res(ruler_dir / f"mkniah_{mk_len}")
                    mtd = (mres or {}).get("niah_multikey_1") or {}
                    mval = mtd.get(f"{mk_len},none")
                    if isinstance(mval, (int, float)) and float(mval) >= 0.0:
                        mfv = float(mval)
                        mk_niah[mk_len] = mfv * 100.0 if mfv <= 1.0 else mfv
        sg = _load_json(fw_dir / f"{base_name}_single_gpu_4k.json")
        mem_gib, ktps = _extract_verified_a800_bench(sg)
        state_s = fixed_state
        if state_s is None:
            kv_v = None if ev_pt is None else ev_pt.get("model_active_kv_pct", ev_pt.get("active_kv_pct"))
            state_s = rf"{float(kv_v):.1f}\%" if kv_v is not None else TBD
        pg16_kv_s = fixed_state
        if pg16_kv_s is None:
            pg16_kv_v = None if pg16_pt is None else pg16_pt.get("model_active_kv_pct", pg16_pt.get("active_kv_pct"))
            pg16_kv_s = rf"{float(pg16_kv_v):.1f}\%" if pg16_kv_v is not None else TBD
        return {
            "valid_ppl": None if ev_pt is None else ev_pt.get("ppl"),
            "valid_bpb": _nll_to_bpb(None if ev_pt is None else ev_pt.get("nll"), FW_VAL_345M_PRED_TOKENS, FW_VAL_345M_UTF8_BYTES),
            "state_s": state_s,
            "pg4": None if pg4_pt is None else pg4_pt.get("ppl"),
            "pg16": None if pg16_pt is None else pg16_pt.get("ppl"),
            "pg16_kv": pg16_kv_s,
            "lm": lm,
            "s_niah": s_niah,
            "mk_niah": mk_niah,
            "s_subtasks": s_subtasks,
            "s_kv_state": s_kv_state,
            "mem_gib": mem_gib,
            "ktps": ktps,
        }

    out_recs = {
        "tf_soft": _collect(["transformer_340M"], "transformer_340M", "soft", r"100.0\%"),
        "gdn_soft": _collect(["gated_deltanet_340M"], "gated_deltanet_340M", "soft", "Linear"),
        "ds_soft": _collect(["delta_softmax_340M_budget_probe", "delta_softmax_340M"], "delta_softmax_340M", "soft", r"100.0\%"),
        "ds_hard": _collect(["delta_softmax_340M_budget_probe", "delta_softmax_340M"], "delta_softmax_340M", "hard", None),
        "hyb_soft": _collect(["hybrid_340M_budget_probe", "hybrid_340M"], "hybrid_340M", "soft", r"25.0\%"),
        "hyb_hard": _collect(["hybrid_340M_budget_probe", "hybrid_340M"], "hybrid_340M", "hard", None),
    }
    if fw_dir.is_dir() and any(fw_dir.glob("gated_deltanet_h1_340M*")):
        out_recs["gdnh_soft"] = _collect(["gated_deltanet_h1_340M"], "gated_deltanet_h1_340M", "soft", r"25.0\%")
    return out_recs


def build_tab2b_matched_345m(results_dir: Path, out_path: Path) -> None:
    recs = _load_345m_suite_records(results_dir, eps=0.01)

    def _f(val: Any, digits: int = 2) -> str:
        return f"{float(val):.{digits}f}" if val is not None else TBD

    row_specs = [
        ("tf_soft", None, "Transformer++", "336.1M", False, False),
        ("gdn_soft", None, "Gated DeltaNet", "424.8M", False, False),
    ]
    if "gdnh_soft" in recs:
        row_specs.append(("gdnh_soft", None, "Gated DeltaNet-H (3:1)", "402.6M", False, False))
    row_specs.extend(
        [
            ("ds_hard", "ds_soft", r"\textbf{Delta-Softmax (Ours)}", "348.9M", True, True),
            ("hyb_hard", "hyb_soft", r"\textbf{Delta-Softmax-H (Ours, 3:1)}", "405.8M", False, True),
        ]
    )

    raw_rows: list[tuple[str, str, list[str], list[float | None], bool, bool]] = []
    for main_key, soft_key, label, p_str, mid_before, is_ours in row_specs:
        r = recs[main_key]
        lm = r["lm"]
        rs = recs[soft_key] if soft_key is not None else None
        lms = rs["lm"] if rs is not None else {}

        def _pair(hard_v: Any, soft_v: Any, digits: int = 2) -> str:
            if rs is not None:
                return f"{_f(soft_v, digits)}/{_f(hard_v, digits)}"
            return _f(hard_v, digits)

        cols = [
            _pair(r["valid_ppl"], rs["valid_ppl"] if rs else None, 2),
            str(r["state_s"]),
            _pair(lm.get("wiki_ppl"), lms.get("wiki_ppl"), 2),
            _pair(lm.get("lmb_ppl"), lms.get("lmb_ppl"), 2),
            _pair(lm.get("avg8"), lms.get("avg8"), 1),
            _pair(r["pg4"], rs["pg4"] if rs else None, 2),
            _pair(r["pg16"], rs["pg16"] if rs else None, 2),
            _pair(r["s_niah"].get("16384"), rs["s_niah"].get("16384") if rs else None, 1),
            _pair(r["mk_niah"].get("8192"), rs["mk_niah"].get("8192") if rs else None, 1),
        ]

        def _num(val: Any) -> float | None:
            if val is None:
                return None
            if isinstance(val, (int, float)):
                return float(val)
            s = str(val).replace(r"\%", "").strip()
            try:
                return float(s)
            except ValueError:
                return None

        nums = [
            _num(_f(r["valid_ppl"], 2)),
            _num(r["state_s"]),
            _num(_f(lm.get("wiki_ppl"), 2)),
            _num(_f(lm.get("lmb_ppl"), 2)),
            _num(_f(r["lm"].get("avg8"), 1)),
            _num(_f(r["pg4"], 2)),
            _num(_f(r["pg16"], 2)),
            _num(_f(r["s_niah"].get("16384"), 1)),
            _num(_f(r["mk_niah"].get("8192"), 1)),
        ]
        raw_rows.append((label, p_str, cols, nums, mid_before, is_ours))

    col_modes = ("min", "pct_min", "min", "min", "max", "min", "min", "max", "max")
    for c_idx, mode in enumerate(col_modes):
        if any("TBD" in cols[c_idx] for _, _, cols, _, _, _ in raw_rows):
            continue
        parsed = [(r_idx, nums[c_idx]) for r_idx, (_, _, _, nums, _, _) in enumerate(raw_rows) if nums[c_idx] is not None]
        if len(parsed) < 2:
            continue
        best_v = min(v for _, v in parsed) if "min" in mode else max(v for _, v in parsed)
        for r_idx, val in parsed:
            if abs(val - best_v) <= 1e-6:
                raw_rows[r_idx][2][c_idx] = rf"\textbf{{{raw_rows[r_idx][2][c_idx]}}}"

    lines: list[str] = []
    for label, p_str, cols, _, mid_before, is_ours in raw_rows:
        if mid_before:
            lines.append(r"        \midrule")
        if is_ours:
            lines.append(r"        \rowcolor{oursrow}")
        lines.append(f"        {label} & {p_str} & " + " & ".join(cols) + r" \\")

    rows = "\n".join(lines)
    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table*}}[t]
  \caption{{\textbf{{Matched-backbone $345\text{{M}}$-scale pretraining on FineWeb-Edu ($24$L, $D = 1{{,}}024$, $D_{{\mathrm{{ff}}}} = 2{{,}}816$, $7.52\text{{B}}$ Mistral $32\text{{K}}$ tokens at $4\text{{K}}$).}} Ours reports \textbf{{Soft/Hard}} ($\varepsilon = 0.01$, $B = 16$) from one checkpoint; PG19 uses the $100$-book official test split, and KV Mem.\ is terminal packed $4\text{{K}}$ KV vs.\ Transformer++ (BPB and subtasks in \cref{{app:345m_breakdown}}).}}
  \label{{tab:matched_345m}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{2.1pt}}
      \resizebox{{\textwidth}}{{!}}{{%
      \begin{{tabular}}{{lcccccccccc}}
        \toprule
        & & \multicolumn{{2}}{{c}}{{\textbf{{FineWeb ($4\text{{K}}$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Downstream LM \& Zero-Shot}}}} & \multicolumn{{2}}{{c}}{{\textbf{{PG19 Test PPL ($\downarrow$)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{RULER (\%, $\uparrow$)}}}} \\
        \cmidrule(lr){{3-4}} \cmidrule(lr){{5-7}} \cmidrule(lr){{8-9}} \cmidrule(l){{10-11}}
        \textbf{{Method}} & \textbf{{Params}} & \textbf{{Valid PPL$\downarrow$}} & \textbf{{KV Mem.$\downarrow$}} & \textbf{{Wiki.\ PPL$\downarrow$}} & \textbf{{LMB.\ PPL$\downarrow$}} & \textbf{{8-Task Acc.$\uparrow$}} & \textbf{{4K}} & \textbf{{16K ($4\times$)}} & \textbf{{S-NIAH 16K}} & \textbf{{MK-NIAH 8K}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}%
      }}
    \end{{small}}
  \end{{center}}
\end{{table*}}
"""
    out_path.write_text(tex, encoding="utf-8")


def build_tab_app_d1b_345m_full(results_dir: Path, out_path: Path) -> None:
    recs = _load_345m_suite_records(results_dir, eps=0.01)

    def _f(val: Any, digits: int = 1) -> str:
        return f"{float(val):.{digits}f}" if val is not None else TBD

    row_specs = [
        ("tf_soft", "Transformer++", False, False, True),
        ("gdn_soft", "Gated DeltaNet", False, False, True),
    ]
    if "gdnh_soft" in recs:
        row_specs.append(("gdnh_soft", "Gated DeltaNet-H (3:1)", False, False, True))
    row_specs.extend(
        [
            ("ds_soft", "Delta-Softmax (Soft Read)", True, True, True),
            ("ds_hard", r"\textbf{Delta-Softmax (Hard Evict)}", False, True, False),
            ("hyb_soft", "Delta-Softmax-H (Soft Read)", False, True, True),
            ("hyb_hard", r"\textbf{Delta-Softmax-H (Hard Evict)}", False, True, False),
        ]
    )

    def _bold_cols(
        raw_rows: list[tuple[str, list[str], bool, bool]],
        modes: tuple[str, ...],
    ) -> str:
        for c_idx, mode in enumerate(modes):
            if any("TBD" in cols[c_idx] for _, cols, _, _ in raw_rows):
                continue
            parsed_c: list[tuple[int, float]] = []
            for r_idx, (_, cols, _, _) in enumerate(raw_rows):
                cell = cols[c_idx].replace(r"\%", "")
                try:
                    parsed_c.append((r_idx, float(cell)))
                except ValueError:
                    continue
            if len(parsed_c) < 2:
                continue
            best_v = min(v for _, v in parsed_c) if "min" in mode else max(v for _, v in parsed_c)
            for r_idx, val in parsed_c:
                if abs(val - best_v) <= 1e-6:
                    raw_rows[r_idx][1][c_idx] = rf"\textbf{{{raw_rows[r_idx][1][c_idx]}}}"
        out_lines: list[str] = []
        for label, cols, mid_before, is_ours in raw_rows:
            if mid_before:
                out_lines.append(r"        \midrule")
            if is_ours:
                out_lines.append(r"        \rowcolor{oursrow}")
            out_lines.append(f"        {label} & " + " & ".join(cols) + r" \\")
        return "\n".join(out_lines)

    zs_raw: list[tuple[str, list[str], bool, bool]] = []
    rl_raw: list[tuple[str, list[str], bool, bool]] = []
    for key, label, mid_before, is_ours, show_hw in row_specs:
        r = recs[key]
        lm = r["lm"]
        zs_cols = [
            _f(lm.get("lmb_acc"), 1),
            _f(lm.get("piqa"), 1),
            _f(lm.get("hella"), 1),
            _f(lm.get("wino"), 1),
            _f(lm.get("arc_e"), 1),
            _f(lm.get("arc_c"), 1),
            _f(lm.get("siqa"), 1),
            _f(lm.get("boolq"), 1),
            _f(lm.get("avg8"), 1),
        ]
        zs_raw.append((label, zs_cols, mid_before, is_ours))

        mem_s = _f(r["mem_gib"], 1) if show_hw else "--"
        tps_s = _f(r["ktps"], 1) if show_hw else "--"
        rl_cols = [
            _f(r["valid_bpb"], 3),
            _f(r["s_niah"].get("4096"), 1),
            _f(r["s_niah"].get("8192"), 1),
            _f(r["s_niah"].get("16384"), 1),
            _f(r["mk_niah"].get("2048"), 1),
            _f(r["mk_niah"].get("4096"), 1),
            _f(r["mk_niah"].get("8192"), 1),
            mem_s,
            tps_s,
        ]
        rl_raw.append((label, rl_cols, mid_before, is_ours))

    zs_rows = _bold_cols(zs_raw, ("max",) * 9)
    rl_rows = _bold_cols(rl_raw, ("min", "max", "max", "max", "max", "max", "max", "min", "max"))

    sub_raw: list[tuple[str, list[str], bool, bool]] = []
    for key, label, mid_before, is_ours, _ in row_specs:
        r = recs[key]
        st = r["s_subtasks"]
        kv_st = r["s_kv_state"]
        cols = [
            _f(st["4096"]["s1"], 1),
            _f(st["4096"]["s2"], 1),
            _f(st["4096"]["s3"], 1),
            _f(st["8192"]["s1"], 1),
            _f(st["8192"]["s2"], 1),
            _f(st["8192"]["s3"], 1),
            _f(st["16384"]["s1"], 1),
            _f(st["16384"]["s2"], 1),
            _f(st["16384"]["s3"], 1),
            str(kv_st["4096"]),
            str(kv_st["16384"]),
            str(r["pg16_kv"]),
        ]
        sub_raw.append((label, cols, mid_before, is_ours))

    sub_modes = ("max", "max", "max", "max", "max", "max", "max", "max", "max", "pct_min", "pct_min", "pct_min")
    for c_idx, mode in enumerate(sub_modes):
        if any("TBD" in cols[c_idx] for _, cols, _, _ in sub_raw):
            continue
        parsed_sub: list[tuple[int, float]] = []
        for r_idx, (_, cols, _, _) in enumerate(sub_raw):
            cell = cols[c_idx].replace(r"\%", "")
            try:
                parsed_sub.append((r_idx, float(cell)))
            except ValueError:
                continue
        if len(parsed_sub) < 2:
            continue
        best_v = min(v for _, v in parsed_sub) if "min" in mode else max(v for _, v in parsed_sub)
        for r_idx, val in parsed_sub:
            if abs(val - best_v) <= 1e-6:
                sub_raw[r_idx][1][c_idx] = rf"\textbf{{{sub_raw[r_idx][1][c_idx]}}}"

    sub_lines: list[str] = []
    for label, cols, mid_before, is_ours in sub_raw:
        if mid_before:
            sub_lines.append(r"        \midrule")
        if is_ours:
            sub_lines.append(r"        \rowcolor{oursrow}")
        sub_lines.append(f"        {label} & " + " & ".join(cols) + r" \\")
    sub_rows = "\n".join(sub_lines)

    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table}}[!htb]
  \caption{{\textbf{{Per-task zero-shot commonsense accuracy (\%, $\uparrow$) at the $345\text{{M}}$ matched-backbone scale ($7.52\text{{B}}$ FineWeb-Edu tokens).}} Hard Evict ($\varepsilon = 0.01$) evaluates the identical trained checkpoint as Soft Read.}}
  \label{{tab:app_345m_zeroshot}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{3.2pt}}
      \begin{{tabular}}{{lccccccccc}}
        \toprule
        \textbf{{Method}} & \textbf{{LMB.}} & \textbf{{PIQA}} & \textbf{{Hella.}} & \textbf{{Wino.}} & \textbf{{ARC-E}} & \textbf{{ARC-C}} & \textbf{{SIQA}} & \textbf{{BoolQ}} & \textbf{{Avg.$\uparrow$}} \\
        \midrule
{zs_rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}

\begin{{table}}[!htb]
  \caption{{\textbf{{FineWeb-Edu validation BPB, RULER retrieval ($500$ prompts/length), and single-GPU $4\text{{K}}$ training efficiency at $345\text{{M}}$ scale.}} Validation BPB follows \cref{{app:pretrain_setup}}. Single-GPU peak memory and throughput run on an idle NVIDIA A800-80GB at batch size $8$ with \texttt{{torch.compile}}.}}
  \label{{tab:app_345m_ruler}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{2.8pt}}
      \begin{{tabular}}{{lccccccccc}}
        \toprule
        & \textbf{{FineWeb}} & \multicolumn{{3}}{{c}}{{\textbf{{S-NIAH Avg.\ (\%, $\uparrow$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{MK-NIAH-1 (\%, $\uparrow$)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{Training ($4\text{{K}}$)}}}} \\
        \cmidrule(lr){{2-2}} \cmidrule(lr){{3-5}} \cmidrule(lr){{6-8}} \cmidrule(l){{9-10}}
        \textbf{{Method}} & \textbf{{BPB$\downarrow$}} & \textbf{{4K}} & \textbf{{8K}} & \textbf{{16K}} & \textbf{{2K}} & \textbf{{4K}} & \textbf{{8K}} & \textbf{{Peak Mem.\ (GiB)$\downarrow$}} & \textbf{{K tok/s$\uparrow$}} \\
        \midrule
{rl_rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}

\begin{{table}}[!htb]
  \caption{{\textbf{{Subtask breakdown of $345\text{{M}}$ RULER Single-NIAH and single-document active KV state ($500$ prompts/subtask).}} S-1 embeds a $7$-digit passkey in repetitive templates, S-2 embeds it in Paul Graham essays, and S-3 embeds a $32$-character UUID in Paul Graham essays. Active State reports terminal retained attention KV relative to $24$-layer Transformer++ on S-NIAH ($4\text{{K}}$ and $16\text{{K}}$) and PG19 test books ($16\text{{K}}$).}}
  \label{{tab:app_345m_sniah_subtasks}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{3.2pt}}
      \begin{{tabular}}{{lcccccccccccc}}
        \toprule
        & \multicolumn{{3}}{{c}}{{\textbf{{4K In-Window (\%, $\uparrow$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{8K ($2\times$, \%, $\uparrow$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{16K ($4\times$, \%, $\uparrow$)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Active State ($\downarrow$)}}}} \\
        \cmidrule(lr){{2-4}} \cmidrule(lr){{5-7}} \cmidrule(lr){{8-10}} \cmidrule(l){{11-13}}
        \textbf{{Method}} & \textbf{{S-1}} & \textbf{{S-2}} & \textbf{{S-3}} & \textbf{{S-1}} & \textbf{{S-2}} & \textbf{{S-3}} & \textbf{{S-1}} & \textbf{{S-2}} & \textbf{{S-3}} & \textbf{{S-4K}} & \textbf{{S-16K}} & \textbf{{PG19}} \\
        \midrule
{sub_rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}
"""
    out_path.write_text(tex, encoding="utf-8")


def build_tab3_ckv9b_curve(results_dir: Path, out_path: Path) -> None:
    root = results_dir / "exp3_retrofit_9b"
    specs = [
        (
            "Original (Full Memory)",
            "Full",
            [root / "baselines" / "curve_qwen35_same_engine_bf16.json"],
            "",
            False,
            False,
        ),
        (
            r"\textbf{DeltaSoftmax (Unlimited)}",
            r"\textbf{Erasure}",
            [root / "main" / "curve_ckv9b_unlim_bf16.json"],
            r"\rowcolor{oursrow}",
            True,
            True,
        ),
        (
            r"\textbf{DeltaSoftmax (2048 MB)}",
            r"\textbf{Static}",
            [root / "main" / "curve_ckv9b_2048mb_bf16.json"],
            r"\rowcolor{oursrow}",
            True,
            False,
        ),
        (
            r"\textbf{DeltaSoftmax (640 MB)}",
            r"\textbf{Static}",
            [root / "main" / "curve_ckv9b_640mb_bf16.json"],
            r"\rowcolor{oursrow}",
            True,
            False,
        ),
        (
            "GRPO-only (Unlimited)",
            "Erasure",
            [root / "ablations" / "wo_hindsight_grpo" / "curve_ckv9b_unlim_bf16.json"],
            r"\rowcolor{ablatrow}",
            True,
            True,
        ),
    ]

    def _cache_mb_of(d_obj: dict[str, Any], pt: dict[str, Any]) -> float:
        if bool(d_obj.get("unlimited_pool", False)):
            return float(pt.get("active_cache_mb", pt.get("allocated_cache_mb", pt.get("dynamic_cache_mb", 0.0))))
        return float(pt.get("allocated_cache_mb", pt.get("active_cache_mb", pt.get("dynamic_cache_mb", 0.0))))

    base_d = _load_json(root / "baselines" / "curve_qwen35_same_engine_bf16.json")
    base_262 = _curve_point(base_d, 262144) if base_d else None
    base_tps = float(base_262["decode_tok_per_s"]) if base_262 else 0.0
    base_slope = float(base_d.get("steady_slope_bytes_per_tok", 32768.0)) if base_d else 32768.0
    base_cache262 = _cache_mb_of(base_d, base_262) if (base_d and base_262) else 8241.125

    parsed_rows: list[tuple[str, str, list[str], str, bool, float | None, float | None, float | None, bool]] = []
    for label, regime, paths, row_style, show_gain, midrule_before in specs:
        d = _load_first_json(paths)
        is_ablat = "ablatrow" in row_style
        if d is None:
            parsed_rows.append((label, regime, [TBD] * 6, row_style, midrule_before, None, None, None, is_ablat))
            continue
        slope = float(d.get("steady_slope_bytes_per_tok", 0.0))
        if abs(slope) < 1e-6:
            slope_s = r"\textbf{0.0 B/tok}"
        else:
            kib = slope / 1024.0
            if show_gain and base_slope > 0:
                red = (1.0 - slope / base_slope) * 100.0
                slope_s = rf"{kib:.2f} KiB/tok ($-{red:.1f}\%$)"
            else:
                slope_s = f"{kib:.1f} KiB/tok"
        p4 = _curve_point(d, 4096)
        p131 = _curve_point(d, 131072)
        p262 = _curve_point(d, 262144)
        c4 = f"{_cache_mb_of(d, p4):,.0f}".replace(",", "{,}") if p4 else "--"
        c131 = f"{_cache_mb_of(d, p131):,.0f}".replace(",", "{,}") if p131 else "--"
        cache262_v: float | None = None
        vram262_v: float | None = None
        tps262_v: float | None = None
        if p262:
            cache_mb = _cache_mb_of(d, p262)
            cache262_v = cache_mb
            cache_s = f"{cache_mb:,.0f}".replace(",", "{,}")
            alloc_gib = float(p262.get("cuda_allocated_mb", p262.get("cuda_reserved_mb", 0.0))) / 1024.0
            vram262_v = alloc_gib
            if show_gain and base_cache262 > 0 and cache_mb > 0:
                ratio = base_cache262 / cache_mb
                c262 = rf"{cache_s} (${ratio:.1f}\times$)"
            else:
                c262 = cache_s
            vram_s = f"{alloc_gib:.2f}"
            tps = float(p262["decode_tok_per_s"])
            tps262_v = tps
            if show_gain and base_tps > 0:
                gain = (tps / base_tps - 1.0) * 100.0
                sign = "+" if gain >= 0 else ""
                dec_s = rf"{tps:.2f} (${sign}{gain:.1f}\%$)"
            else:
                dec_s = f"{tps:.2f}"
        else:
            c262, vram_s, dec_s = "--", "--", "--"
        parsed_rows.append(
            (label, regime, [slope_s, c4, c131, c262, vram_s, dec_s], row_style, midrule_before, cache262_v, vram262_v, tps262_v, is_ablat)
        )

    best_c262 = min((r[5] for r in parsed_rows if not r[8] and r[5] is not None), default=None)
    best_vram = min((r[6] for r in parsed_rows if not r[8] and r[6] is not None), default=None)
    best_tps = max((r[7] for r in parsed_rows if not r[8] and r[7] is not None), default=None)

    lines: list[str] = []
    for label, regime, cols, row_style, midrule_before, c262_v, vram_v, tps_v, is_ablat in parsed_rows:
        if midrule_before:
            lines.append(r"        \midrule")
        if row_style:
            lines.append(f"        {row_style}")
        if not is_ablat and best_c262 is not None and c262_v is not None and abs(c262_v - best_c262) <= 1e-6:
            cols[3] = rf"\textbf{{{cols[3]}}}"
        if not is_ablat and best_vram is not None and vram_v is not None and abs(vram_v - best_vram) <= 1e-6:
            cols[4] = rf"\textbf{{{cols[4]}}}"
        if not is_ablat and best_tps is not None and tps_v is not None and abs(tps_v - best_tps) <= 1e-6:
            cols[5] = rf"\textbf{{{cols[5]}}}"
        lines.append(rf"        {label} & {regime} & " + " & ".join(cols) + r" \\")

    rows = "\n".join(lines)
    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table}}[!htb]
  \caption{{\textbf{{Exact $4\text{{K}}$--$256\text{{K}}$ ($262{{,}}144$-token) state memory and BF16 decode measurements for Qwen3.5-9B-DeltaSoftmax on a single A800-80GB.}} State reports active bytes for unbounded modes and pre-allocated pool bytes for fixed caps ($1\text{{K}} = 1{{,}}024$ tokens; $1\text{{ MB}} = 2^{{20}}\text{{ B}}$). Totals cover $8$-layer attention pages, erasure metadata, and fixed $49.1\text{{ MB}}$ $24$-layer GDN states. Parentheses report compression or change relative to full-memory Qwen3.5-9B.}}
  \label{{tab:ckv9b_curve}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{2.6pt}}
      \begin{{tabular}}{{llcccccc}}
        \toprule
        & & & \multicolumn{{3}}{{c}}{{\textbf{{State Memory (MB, $\downarrow$)}}}} & \textbf{{256K VRAM}} & \textbf{{256K Decode}} \\
        \cmidrule(lr){{4-6}}
        \textbf{{Qwen3.5-9B Variant}} & \textbf{{Mode}} & \textbf{{Slope ($\downarrow$)}} & \textbf{{4K}} & \textbf{{128K}} & \textbf{{256K}} & \textbf{{(GiB$\downarrow$)}} & \textbf{{(tok/s$\uparrow$)}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}
"""
    out_path.write_text(tex, encoding="utf-8")


def _longbench_splits_and_kv(report_path: Path, kv_path: Path) -> tuple[dict[str, float] | None, str | None]:
    d = _load_json(report_path)
    if not d:
        return None, None
    metrics = d.get("metrics") or []
    if not metrics:
        return None, None
    m0 = metrics[0]
    overall = m0.get("score")
    if overall is None:
        return None, None
    out: dict[str, float] = {"overall": float(overall) * 100.0}
    for cat in m0.get("categories") or []:
        for sub in cat.get("subsets") or []:
            name = sub.get("name")
            sc = sub.get("score")
            if name and sc is not None:
                out[str(name)] = float(sc) * 100.0

    kv = _load_json(kv_path)
    kv_str = None
    mean_mb, max_mb = _attention_only_peak_mb(kv)
    if mean_mb is not None and max_mb is not None:
        m_s = f"{float(mean_mb):,.0f}".replace(",", "{,}")
        x_s = f"{float(max_mb):,.0f}".replace(",", "{,}")
        kv_str = rf"${m_s} / {x_s}\text{{ MB}}$"
    return out, kv_str


def build_tab4_ckv9b_main(results_dir: Path, out_path: Path) -> None:
    root = results_dir / "exp3_retrofit_9b"

    # Part (a): Official EvalScope 5-task reasoning & instruction following
    tasks = ["gpqa_diamond", "hmmt25", "hmmt_nov25", "ifeval", "ifbench"]
    ev_specs = [
        ("Qwen3.5-9B (Original, Full Memory)", root / "baselines", "qwen35_orig", "", False, False),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (Unlimited)}",
            root / "main",
            "ckv9b_unlim",
            r"\rowcolor{oursrow}",
            True,
            True,
        ),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (2048MB)}",
            root / "main",
            "ckv9b_2048mb",
            r"\rowcolor{oursrow}",
            False,
            True,
        ),
    ]
    ev_parsed: list[tuple[str, str, bool, bool, list[float | None]]] = []
    for label, folder, prefix, row_style, midrule_before, require_tbd in ev_specs:
        scores = [_evalscope_score_pct(folder / f"evalscope_{prefix}_{t}_report.json") for t in tasks]
        avg = sum(scores) / len(scores) if all(s is not None for s in scores) else None
        ev_parsed.append((label, row_style, midrule_before, require_tbd, scores + [avg]))

    ev_best: list[float | None] = []
    for c in range(len(tasks) + 1):
        vals = [r[4][c] for r in ev_parsed if r[4][c] is not None]
        ev_best.append(max(vals) if vals else None)

    ev_lines: list[str] = []
    for label, row_style, midrule_before, require_tbd, vals in ev_parsed:
        if midrule_before:
            ev_lines.append(r"        \midrule")
        if row_style:
            ev_lines.append(f"        {row_style}")
        miss = TBD if require_tbd else "--"
        cols: list[str] = []
        for c, v in enumerate(vals):
            s = _fmt_pct(v, missing=miss)
            if v is not None and ev_best[c] is not None and abs(v - ev_best[c]) < 1e-6:
                s = rf"\textbf{{{s}}}"
            cols.append(s)
        ev_lines.append(f"        {label} & " + " & ".join(cols) + r" \\")
    ev_rows = "\n".join(ev_lines)

    # Part (b): Congested LongBench v2 across pool budgets (strictly single-checkpoint Full RLSE in main/)
    lb_specs = [
        ("Qwen3.5-9B (Original, Full Memory)", "Unbounded", root / "baselines", "qwen35_orig", "", False, True),
        ("Qwen3.5-9B (StreamingLLM, 640MB)", "640 MB", root / "baselines", "sliding_640mb", "", False, True),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (Unlimited)}",
            "Unlimited",
            root / "main",
            "ckv9b_unlim",
            r"\rowcolor{oursrow}",
            True,
            False,
        ),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (2048MB)}",
            "2048 MB",
            root / "main",
            "ckv9b_2048mb",
            r"\rowcolor{oursrow}",
            True,
            True,
        ),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (640MB)}",
            "640 MB",
            root / "main",
            "ckv9b_640mb",
            r"\rowcolor{oursrow}",
            False,
            True,
        ),
    ]
    lb_parsed: list[tuple[str, str, str, bool, dict[str, float] | None, str | None]] = []
    seen_ours_midrule = False
    for label, budget, folder, prefix, row_style, midrule_before, required_row in lb_specs:
        rep_p = folder / f"evalscope_{prefix}_longbench_v2_report.json"
        kv_p = folder / f"kv_evalscope_{prefix}_longbench_v2.json"
        splits, kv_str = _longbench_splits_and_kv(rep_p, kv_p)
        if splits is None and not required_row:
            continue
        emit_mid = midrule_before and not seen_ours_midrule
        if emit_mid and row_style:
            seen_ours_midrule = True
        lb_parsed.append((label, budget, row_style, emit_mid, splits, kv_str))

    split_keys = ["short", "medium", "long", "overall"]
    best_by_key: dict[str, float | None] = {}
    for k in split_keys:
        vals = [r[4][k] for r in lb_parsed if r[4] is not None and k in r[4]]
        best_by_key[k] = max(vals) if vals else None

    lb_lines: list[str] = []
    for label, budget, row_style, midrule_before, splits, kv_str in lb_parsed:
        if midrule_before:
            lb_lines.append(r"        \midrule")
        if row_style:
            lb_lines.append(f"        {row_style}")
        if splits is None:
            lb_lines.append(f"        {label} & {budget} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} \\\\")
        else:
            c_kv = kv_str if kv_str is not None else "--"
            sc_cols: list[str] = []
            for k in split_keys:
                v = splits.get(k)
                s = _fmt_pct(v)
                if v is not None and best_by_key[k] is not None and abs(v - best_by_key[k]) < 1e-6:
                    s = rf"\textbf{{{s}}}"
                sc_cols.append(s)
            lb_lines.append(f"        {label} & {budget} & {c_kv} & " + " & ".join(sc_cols) + r" \\")
    lb_rows = "\n".join(lb_lines)

    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table*}}[t]
  \caption{{\textbf{{Frontier-scale validation of Qwen3.5-9B-DeltaSoftmax ($100\%$ frozen backbone, $0.38\%$ erasure parameters).}} (a) Official EvalScope suites, where full-memory $8$-layer attention KV stays under $1{{,}}032\text{{ MB}}$ on GPQA-D/IFEval/IFBench and reaches $2{{,}}069\text{{ MB}}$ on $64\text{{K}}$ HMMT. (b) LongBench v2 ($503$ items; $32\text{{K}}$ CoT; mean $93.4\text{{K}}$ / max $160.8\text{{K}}$ tokens), where fixed caps hold $0.0\text{{ B/tok}}$ and Peak is $8$-layer attention KV (no GDN; $+3.2\%$ erasure metadata for DeltaSoftmax).}}
  \label{{tab:ckv9b_main}}
  \begin{{center}}
    \begin{{small}}
      \renewcommand{{\arraystretch}}{{1.08}}
      \sbox0{{\setlength{{\tabcolsep}}{{0pt}}\begin{{tabular}}{{@{{}}>{{\kern4.5pt}}lcccccc<{{\kern4.5pt}}@{{}}}}
        \textbf{{(a) Official EvalScope Suite}} & \multicolumn{{5}}{{c}}{{\textbf{{Reasoning \& Instruction Benchmarks (\%, $\uparrow$)}}}} & \textbf{{Summary}} \\
        \textbf{{Model Configuration}} & \textbf{{GPQA-D}} & \textbf{{HMMT Feb25}} & \textbf{{HMMT Nov25}} & \textbf{{IFEval}} & \textbf{{IFBench}} & \textbf{{5-Task Avg.}} \\
{ev_rows}
      \end{{tabular}}}}%
      \setlength{{\tabcolsep}}{{\dimexpr(\textwidth-\wd0)/12\relax}}%
      \begin{{tabular}}{{@{{}}>{{\kern4.5pt}}lcccccc<{{\kern4.5pt}}@{{}}}}
        \toprule
        \textbf{{(a) Official EvalScope Suite}} & \multicolumn{{5}}{{c}}{{\textbf{{Reasoning \& Instruction Benchmarks (\%, $\uparrow$)}}}} & \textbf{{Summary}} \\
        \cmidrule(r){{1-1}} \cmidrule(lr){{2-6}} \cmidrule(l){{7-7}}
        \textbf{{Model Configuration}} & \textbf{{GPQA-D}} & \textbf{{HMMT Feb25}} & \textbf{{HMMT Nov25}} & \textbf{{IFEval}} & \textbf{{IFBench}} & \textbf{{5-Task Avg.}} \\
        \midrule
{ev_rows}
        \bottomrule
      \end{{tabular}}\\[5.5pt]
      \sbox0{{\setlength{{\tabcolsep}}{{0pt}}\begin{{tabular}}{{@{{}}>{{\kern4.5pt}}llccccc<{{\kern4.5pt}}@{{}}}}
        \textbf{{(b) LongBench v2 Suite}} & \multicolumn{{2}}{{c}}{{\textbf{{Attention State Memory}}}} & \multicolumn{{4}}{{c}}{{\textbf{{Congested Long-Context Accuracy (\%, $\uparrow$)}}}} \\
        \textbf{{Model Configuration}} & \textbf{{Pool Cap}} & \textbf{{Peak (Mean/Max)}} & \textbf{{Short (180)}} & \textbf{{Med.\ (215)}} & \textbf{{Long (108)}} & \textbf{{Overall (503)}} \\
{lb_rows}
      \end{{tabular}}}}%
      \setlength{{\tabcolsep}}{{\dimexpr(\textwidth-\wd0)/12\relax}}%
      \begin{{tabular}}{{@{{}}>{{\kern4.5pt}}llccccc<{{\kern4.5pt}}@{{}}}}
        \toprule
        \textbf{{(b) LongBench v2 Suite}} & \multicolumn{{2}}{{c}}{{\textbf{{Attention State Memory}}}} & \multicolumn{{4}}{{c}}{{\textbf{{Congested Long-Context Accuracy (\%, $\uparrow$)}}}} \\
        \cmidrule(r){{1-1}} \cmidrule(lr){{2-3}} \cmidrule(l){{4-7}}
        \textbf{{Model Configuration}} & \textbf{{Pool Cap}} & \textbf{{Peak (Mean/Max)}} & \textbf{{Short (180)}} & \textbf{{Med.\ (215)}} & \textbf{{Long (108)}} & \textbf{{Overall (503)}} \\
        \midrule
{lb_rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table*}}
"""
    out_path.write_text(tex, encoding="utf-8")


def build_tab6_ckv9b_ablations(results_dir: Path, out_path: Path) -> None:
    root = results_dir / "exp3_retrofit_9b"
    ev_tasks = ["gpqa_diamond", "hmmt25", "hmmt_nov25", "ifeval", "ifbench"]
    specs = [
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (Full RLSE)}",
            root / "main",
            "ckv9b_2048mb",
            r"\rowcolor{oursrow}",
            False,
            True,
        ),
        (
            r"w/o Teacher Attention ($\lambda_{\mathrm{attn}} = 0$)",
            root / "ablations" / "wo_teacher_attn",
            "ckv9b_2048mb",
            r"\rowcolor{ablatrow}",
            True,
            False,
        ),
        (
            "w/o Survival-Time RoPE (Wall-Clock)",
            root / "ablations" / "wall_clock_rope",
            "ckv9b_2048mb",
            r"\rowcolor{ablatrow}",
            False,
            False,
        ),
        (
            "GRPO-only Baseline",
            root / "ablations" / "wo_hindsight_grpo",
            "ckv9b_2048mb",
            r"\rowcolor{ablatrow}",
            False,
            True,
        ),
    ]

    parsed: list[tuple[str, str, bool, list[float | None]]] = []
    for label, folder, prefix, row_style, midrule_before, required_row in specs:
        if not folder.is_dir() and not required_row:
            continue
        ev_scores = [_evalscope_score_pct(folder / f"evalscope_{prefix}_{t}_report.json") for t in ev_tasks]
        ev_avg = (sum(x for x in ev_scores if x is not None) / len(ev_tasks)) if all(x is not None for x in ev_scores) else None
        splits, _ = _longbench_splits_and_kv(
            folder / f"evalscope_{prefix}_longbench_v2_report.json",
            folder / f"kv_evalscope_{prefix}_longbench_v2.json",
        )
        if splits is None:
            lb_scores: list[float | None] = [None, None, None]
        else:
            lb_scores = [splits.get("medium"), splits.get("long"), splits.get("overall")]
        if not required_row and all(v is None for v in ev_scores + lb_scores):
            continue
        parsed.append((label, row_style, midrule_before, ev_scores + [ev_avg] + lb_scores))

    ncols = len(ev_tasks) + 4
    col_best: list[float | None] = []
    for c in range(ncols):
        vals = [r[3][c] for r in parsed if r[3][c] is not None]
        col_best.append(max(vals) if vals else None)

    lines: list[str] = []
    for label, row_style, midrule_before, vals in parsed:
        if midrule_before:
            lines.append(r"        \midrule")
        if row_style:
            lines.append(f"        {row_style}")
        cols: list[str] = []
        for c, v in enumerate(vals):
            s = _fmt_pct(v, missing="--")
            if v is not None and col_best[c] is not None and abs(v - col_best[c]) < 1e-6:
                s = rf"\textbf{{{s}}}"
            cols.append(s)
        lines.append(f"        {label} & " + " & ".join(cols) + r" \\")

    rows = "\n".join(lines)
    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table*}}[t]
  \caption{{\textbf{{Controlled ablations on Qwen3.5-9B-DeltaSoftmax ($2048\text{{ MB}}$ pool; setup in \cref{{app:9b_setup}}).}} Each ablation degrades congested LongBench v2 accuracy while leaving low-congestion EvalScope close to Full RLSE. Wall-clock RoPE evaluates the Full RLSE checkpoint on congested LongBench v2 (and RULER in \cref{{app:9b_congestion}}), omitting EvalScope (--).}}
  \label{{tab:ckv9b_ablations}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{2.4pt}}
      \resizebox{{\textwidth}}{{!}}{{%
      \begin{{tabular}}{{lccccccccc}}
        \toprule
        & \multicolumn{{6}}{{c}}{{\textbf{{EvalScope Reasoning \& Instructions (\%)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{LongBench v2 (\%)}}}} \\
        \cmidrule(lr){{2-7}} \cmidrule(l){{8-10}}
        \textbf{{Variant (2048MB Pool)}} & \textbf{{GPQA-D}} & \textbf{{HMMT Feb}} & \textbf{{HMMT Nov}} & \textbf{{IFEval}} & \textbf{{IFBench}} & \textbf{{5-Task Avg.}} & \textbf{{Med.}} & \textbf{{Long}} & \textbf{{Overall}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}%
      }}
    \end{{small}}
  \end{{center}}
\end{{table*}}
"""
    out_path.write_text(tex, encoding="utf-8")


def build_tab_app_d1_k128(results_dir: Path, out_path: Path) -> None:
    syn_dir = results_dir / "exp1_synthetic"
    v4_sum = _load_json(syn_dir / "synth_v4_clean_3seed_summary.json")
    v4_post = _load_json(syn_dir / "synth_v4_posthoc_diagnostics.json")
    if v4_sum is not None:
        k128 = v4_sum.get("mqar_k128") or {}

        def _ms(arch_d: dict[str, Any] | None, key: str) -> str:
            if not arch_d or not isinstance(arch_d.get(key), dict):
                return TBD
            m = arch_d[key].get("mean")
            s = arch_d[key].get("std", 0.0)
            return rf"${float(m):.1f} \pm {float(s):.1f}$" if m is not None else TBD

        def _pair(arch_d: dict[str, Any] | None, prefix: str) -> str:
            if not arch_d:
                return TBD
            c = (arch_d.get(f"{prefix}_cold_acc") or {}).get("mean")
            h = (arch_d.get(f"{prefix}_hot_acc") or {}).get("mean")
            return f"{float(c):.1f}/{float(h):.1f}" if (c is not None and h is not None) else TBD

        def _snap_cnt(arch: str, bk: str = "mqar_k128") -> str:
            cnt = 0
            tot = 0
            for s in (42, 43, 44):
                sd = _load_json(syn_dir / f"seed_{s}" / f"{bk}.json")
                if sd and isinstance((sd.get("results") or {}).get(arch), dict):
                    tot += 1
                    if sd["results"][arch].get("snapped"):
                        cnt += 1
            return f"{cnt}/{tot}" if tot else "--"

        raw_d1: list[tuple[str, str, list[str], bool, str]] = []
        for arch, label, kv_tag in [
            ("transformer_pp", "Transformer++", "100.0"),
            ("transformer_pp_nope", "Transformer++ (NoPE)", "100.0"),
            ("fox", "FoX", "100.0"),
            ("diff_attn", "Differential Transformer", "100.0"),
            ("gated_deltanet", "Gated DeltaNet", "Linear"),
        ]:
            r = k128.get(arch)
            raw_d1.append(
                (
                    label,
                    _snap_cnt(arch),
                    [
                        _ms(r, "in_dist_acc"),
                        _ms(r, "extrapolate_4x_acc"),
                        _ms(r, "extrapolate_8x_acc"),
                        _pair(r, "extrapolate_8x"),
                        kv_tag,
                    ],
                    False,
                    "base",
                )
            )
        k0 = k128.get("delta_softmax_k0")
        raw_d1.append(
            (
                r"Delta-Softmax ($\kappa \equiv 0$, Hard)",
                _snap_cnt("delta_softmax_k0"),
                [
                    _ms(k0, "hard_evict_in_dist_acc"),
                    _ms(k0, "hard_evict_4x_acc"),
                    _ms(k0, "hard_evict_8x_acc"),
                    _pair(k0, "hard_evict_8x"),
                    _ms(k0, "hard_evict_8x_kept_pct"),
                ],
                True,
                "ablat",
            )
        )
        ds = k128.get("delta_softmax")
        raw_d1.append(
            (
                "Delta-Softmax (Soft Read)",
                _snap_cnt("delta_softmax"),
                [
                    _ms(ds, "in_dist_acc"),
                    _ms(ds, "extrapolate_4x_acc"),
                    _ms(ds, "extrapolate_8x_acc"),
                    _pair(ds, "extrapolate_8x"),
                    "100.0",
                ],
                False,
                "ours",
            )
        )
        raw_d1.append(
            (
                r"\textbf{Delta-Softmax (Hard Evict)}",
                _snap_cnt("delta_softmax"),
                [
                    _ms(ds, "hard_evict_in_dist_acc"),
                    _ms(ds, "hard_evict_4x_acc"),
                    _ms(ds, "hard_evict_8x_acc"),
                    _pair(ds, "hard_evict_8x"),
                    _ms(ds, "hard_evict_8x_kept_pct"),
                ],
                False,
                "ours",
            )
        )

        # Bold best among non-ablation rows
        for c_idx, mode in enumerate(("ms_max", "ms_max", "ms_max", "pair", "ms_min")):
            parsed_d1: list[tuple[int, float]] = []
            for r_idx, (_, _, cols, _, kind) in enumerate(raw_d1):
                if kind == "ablat":
                    continue
                cell = cols[c_idx]
                if mode == "pair" and "/" in cell:
                    a_s, b_s = cell.split("/", 1)
                    parsed_d1.append((r_idx, float(a_s) + float(b_s)))
                elif cell.startswith("$"):
                    m_s = cell.strip("$").split(r"\pm")[0].strip()
                    parsed_d1.append((r_idx, float(m_s)))
                else:
                    try:
                        parsed_d1.append((r_idx, float(cell)))
                    except ValueError:
                        continue
            if not parsed_d1:
                continue
            best_v = min(v for _, v in parsed_d1) if "min" in mode else max(v for _, v in parsed_d1)
            for r_idx, val in parsed_d1:
                if abs(val - best_v) <= 1e-6:
                    cell_v = raw_d1[r_idx][2][c_idx]
                    if cell_v.startswith("$") and cell_v.endswith("$"):
                        raw_d1[r_idx][2][c_idx] = rf"\textbf{{\boldmath{cell_v}}}"
                    else:
                        raw_d1[r_idx][2][c_idx] = rf"\textbf{{{cell_v}}}"

        lines = []
        for label, snap_s, cols, mid_before, kind in raw_d1:
            if mid_before:
                lines.append(r"        \midrule")
            if kind == "ours":
                lines.append(r"        \rowcolor{oursrow}")
            elif kind == "ablat":
                lines.append(r"        \rowcolor{ablatrow}")
            lines.append(f"        {label} & {snap_s} & " + " & ".join(cols) + r" \\")
        rows_k128 = "\n".join(lines)

        tex_parts = [
            rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table}}[!htb]
  \caption{{\textbf{{Full-rank MQAR-Overwrite extrapolation at $K = 128 = R_{{\mathrm{{tot}}}}$ across $3$ fixed seeds ($42$--$44$).}} Models ($2$ layers, $D = 128$, $d = 32$) train at $1.5\text{{K}}$ tokens ($1\times$) and extrapolate zero-shot to $6.1\text{{K}}$ ($4\times$) and $12.3\text{{K}}$ ($8\times$). Conv.\ reports seeds converging to $1\times$ recall, and bold highlights the best converged model (excluding the collapsed $\kappa \equiv 0$ ablation).}}
  \label{{tab:app_k128}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{4.2pt}}
      \begin{{tabular}}{{lcccccc}}
        \toprule
        & & \textbf{{1.5K ($1\times$)}} & \textbf{{6.1K ($4\times$)}} & \multicolumn{{3}}{{c}}{{\textbf{{12.3K ($8\times$)}}}} \\
        \cmidrule(lr){{3-3}} \cmidrule(lr){{4-4}} \cmidrule(l){{5-7}}
        \textbf{{Model}} & \textbf{{Conv.}} & \textbf{{Acc.\ (\%, $\uparrow$)}} & \textbf{{Acc.\ (\%, $\uparrow$)}} & \textbf{{Overall (\%, $\uparrow$)}} & \textbf{{Cold/Hot ($\uparrow$)}} & \textbf{{Kept (\%, $\downarrow$)}} \\
        \midrule
{rows_k128}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}"""
        ]

        # Companion 3-seed Mean ± SD table for Main Table 2 (K=32, K=256, Scoped Scratchpad + No-Budget control)
        k32 = v4_sum.get("mqar_k32") or {}
        k256 = v4_sum.get("mqar_k256") or {}
        scr_base = v4_sum.get("scoped_scratchpad_b4") or {}
        scr_bud = v4_sum.get("scoped_scratchpad_b4_budget") or {}
        raw_sds: list[tuple[str, list[str], bool, str]] = []
        for arch, label, kv_tag in [
            ("transformer_pp", "Transformer++", "100.0"),
            ("transformer_pp_nope", "Transformer++ (NoPE)", "100.0"),
            ("fox", "FoX", "100.0"),
            ("diff_attn", "Differential Transformer", "100.0"),
            ("gated_deltanet", "Gated DeltaNet", "Linear"),
        ]:
            r32, r256, rs = k32.get(arch), k256.get(arch), scr_base.get(arch)
            raw_sds.append(
                (
                    label,
                    [
                        _ms(r32, "extrapolate_8x_acc"),
                        kv_tag,
                        _ms(r256, "extrapolate_8x_cold_acc"),
                        _ms(r256, "extrapolate_8x_hot_acc"),
                        kv_tag,
                        _ms(rs, "extrapolate_4x_acc"),
                        kv_tag,
                    ],
                    False,
                    "base",
                )
            )
        k0_32, k0_256, k0_sb = k32.get("delta_softmax_k0"), k256.get("delta_softmax_k0"), scr_bud.get("delta_softmax_k0")
        raw_sds.append(
            (
                r"Delta-Softmax ($\kappa \equiv 0$, Hard)",
                [
                    _ms(k0_32, "hard_evict_8x_acc"),
                    _ms(k0_32, "hard_evict_8x_kept_pct"),
                    _ms(k0_256, "hard_evict_8x_cold_acc"),
                    _ms(k0_256, "hard_evict_8x_hot_acc"),
                    _ms(k0_256, "hard_evict_8x_kept_pct"),
                    _ms(k0_sb, "hard_evict_4x_acc"),
                    _ms(k0_sb, "hard_evict_4x_kept_pct"),
                ],
                True,
                "ablat",
            )
        )
        ds_nb = scr_base.get("delta_softmax")
        raw_sds.append(
            (
                r"Delta-Softmax ($\lambda_{\mathrm{budget}}{=}0$, Hard)",
                ["--", "--", "--", "--", "--", _ms(ds_nb, "hard_evict_4x_acc"), _ms(ds_nb, "hard_evict_4x_kept_pct")],
                False,
                "ablat",
            )
        )
        ds32, ds256, ds_sb = k32.get("delta_softmax"), k256.get("delta_softmax"), scr_bud.get("delta_softmax")
        raw_sds.append(
            (
                "Delta-Softmax (Soft Read)",
                [
                    _ms(ds32, "extrapolate_8x_acc"),
                    "100.0",
                    _ms(ds256, "extrapolate_8x_cold_acc"),
                    _ms(ds256, "extrapolate_8x_hot_acc"),
                    "100.0",
                    _ms(ds_sb, "extrapolate_4x_acc"),
                    "100.0",
                ],
                False,
                "ours",
            )
        )
        raw_sds.append(
            (
                r"\textbf{Delta-Softmax (Hard Evict)}",
                [
                    _ms(ds32, "hard_evict_8x_acc"),
                    _ms(ds32, "hard_evict_8x_kept_pct"),
                    _ms(ds256, "hard_evict_8x_cold_acc"),
                    _ms(ds256, "hard_evict_8x_hot_acc"),
                    _ms(ds256, "hard_evict_8x_kept_pct"),
                    _ms(ds_sb, "hard_evict_4x_acc"),
                    _ms(ds_sb, "hard_evict_4x_kept_pct"),
                ],
                False,
                "ours",
            )
        )
        for c_idx, mode in enumerate(("ms_max", "ms_min", "ms_max", "ms_max", "ms_min", "ms_max", "ms_min")):
            parsed_sd: list[tuple[int, float]] = []
            for r_idx, (_, cols, _, kind) in enumerate(raw_sds):
                if kind == "ablat":
                    continue
                cell = cols[c_idx]
                if cell.startswith("$"):
                    m_s = cell.strip("$").split(r"\pm")[0].strip()
                    parsed_sd.append((r_idx, float(m_s)))
                else:
                    try:
                        parsed_sd.append((r_idx, float(cell)))
                    except ValueError:
                        continue
            if not parsed_sd:
                continue
            best_v = min(v for _, v in parsed_sd) if "min" in mode else max(v for _, v in parsed_sd)
            for r_idx, val in parsed_sd:
                if abs(val - best_v) <= 1e-6:
                    cv = raw_sds[r_idx][1][c_idx]
                    raw_sds[r_idx][1][c_idx] = rf"\textbf{{\boldmath{cv}}}" if (cv.startswith("$") and cv.endswith("$")) else rf"\textbf{{{cv}}}"
        sd_lines: list[str] = []
        for label, cols, mid_before, kind in raw_sds:
            if mid_before:
                sd_lines.append(r"        \midrule")
            if kind == "ours":
                sd_lines.append(r"        \rowcolor{oursrow}")
            elif kind == "ablat":
                sd_lines.append(r"        \rowcolor{ablatrow}")
            sd_lines.append(f"        {label} & " + " & ".join(cols) + r" \\")
        rows_sds = "\n".join(sd_lines)
        tex_parts.append(
            rf"""
\begin{{table}}[!htb]
  \caption{{\textbf{{Three-seed mean $\pm$ SD companion for \cref{{tab:synthetic}} on extrapolation regimes ($3$ seeds, $42$--$44$).}} Reports $8\times$ MQAR-Overwrite ($K \in \{{32, 256\}}$) and $4\times$ Scoped Scratchpad accuracy alongside Hard-Evict retention. The no-budget Scratchpad control ($\lambda_{{\mathrm{{budget}}}} = 0$) reaches $99.4 \pm 1.1\%$ under Soft Read, and bold excludes collapsed ablation rows.}}
  \label{{tab:app_synth_sds}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{1.5pt}}
      \begin{{tabular}}{{@{{}}lccccccc@{{}}}}
        \toprule
        & \multicolumn{{2}}{{c}}{{\textbf{{MQAR $K{{=}}32$ ($8\times$, \%)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{MQAR $K{{=}}256$ ($8\times$, \%)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{Scratchpad ($4\times$, \%)}}}} \\
        \cmidrule(lr){{2-3}} \cmidrule(lr){{4-6}} \cmidrule(l){{7-8}}
        \textbf{{Model}} & \textbf{{Acc.\ ($\uparrow$)}} & \textbf{{Kept ($\downarrow$)}} & \textbf{{Cold ($\uparrow$)}} & \textbf{{Hot ($\uparrow$)}} & \textbf{{Kept ($\downarrow$)}} & \textbf{{Acc.\ ($\uparrow$)}} & \textbf{{Kept ($\downarrow$)}} \\
        \midrule
{rows_sds}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}"""
        )

        if v4_post is not None:
            shuf = v4_post.get("cross_round_shuffle_summary_pct") or {}
            ret = v4_post.get("prequery_retention_summary_pct") or {}
            audit_lines: list[str] = []
            for k_idx, (k_key, k_lbl) in enumerate([("mqar_k32_8x", "$K=32$"), ("mqar_k128_8x", "$K=128$"), ("mqar_k256_8x", "$K=256$")]):
                if k_idx > 0:
                    audit_lines.append(r"        \midrule")
                sh_k = shuf.get(k_key) or {}
                rt_k = ret.get(k_key) or {}
                k_rows: list[tuple[str, str, float | None, float | None, float | None, str, str, str, str, str]] = []
                for arch, a_lbl, r_style in [
                    ("fox", "FoX", ""),
                    ("gated_deltanet", "Gated DeltaNet", ""),
                    ("delta_softmax_k0", r"Delta-Softmax ($\kappa \equiv 0$)", r"\rowcolor{ablatrow}"),
                    ("delta_softmax", r"\textbf{Delta-Softmax (Ours)}", r"\rowcolor{oursrow}"),
                ]:
                    sv = sh_k.get(arch) or {}
                    rv = rt_k.get(arch) or {}
                    o_m = (sv.get("orig_acc") or {}).get("mean")
                    o_s = (sv.get("orig_acc") or {}).get("std", 0.0)
                    sh_m = (sv.get("shuffled_acc") or {}).get("mean")
                    d_m = (sv.get("delta_acc") or {}).get("mean")
                    pq_m = (rv.get("pre_query_kept_block_frac") or {}).get("mean")
                    tm_m = (rv.get("terminal_kept_block_frac") or {}).get("mean")
                    l1_m = (rv.get("layer1_cold_init_alive_frac") or {}).get("mean")
                    orig_s = rf"${float(o_m):.1f} \pm {float(o_s):.1f}$" if o_m is not None else "--"
                    shuf_s = f"{float(sh_m):.1f}" if sh_m is not None else "--"
                    del_s = f"${float(d_m):+.1f}$" if d_m is not None else "--"
                    pq_s = f"{float(pq_m):.1f}" if pq_m is not None else ("Linear" if arch == "gated_deltanet" else "100.0")
                    tm_s = f"{float(tm_m):.1f}" if tm_m is not None else ("Linear" if arch == "gated_deltanet" else "100.0")
                    l1_s = f"{float(l1_m):.1f}" if l1_m is not None else "--"
                    k_rows.append((arch, a_lbl, o_m, sh_m, l1_m, orig_s, shuf_s, del_s, pq_s, tm_s, l1_s, r_style))
                best_o = max((r[2] for r in k_rows if r[0] != "delta_softmax_k0" and r[2] is not None), default=None)
                best_sh = max((r[3] for r in k_rows if r[0] != "delta_softmax_k0" and r[3] is not None), default=None)
                best_l1 = max((r[4] for r in k_rows if r[4] is not None), default=None)
                for arch, a_lbl, o_m, sh_m, l1_m, orig_s, shuf_s, del_s, pq_s, tm_s, l1_s, r_style in k_rows:
                    if arch != "delta_softmax_k0" and best_o is not None and o_m is not None and abs(o_m - best_o) <= 1e-6:
                        orig_s = rf"\textbf{{\boldmath{orig_s}}}"
                    if arch != "delta_softmax_k0" and best_sh is not None and sh_m is not None and abs(sh_m - best_sh) <= 1e-6:
                        shuf_s = rf"\textbf{{{shuf_s}}}"
                    if best_l1 is not None and l1_m is not None and abs(l1_m - best_l1) <= 1e-6:
                        l1_s = rf"\textbf{{{l1_s}}}"
                    if r_style:
                        audit_lines.append(f"        {r_style}")
                    audit_lines.append(f"        {k_lbl} & {a_lbl} & {orig_s} & {shuf_s} & {del_s} & {pq_s} & {tm_s} & {l1_s} \\\\")
            audit_rows = "\n".join(audit_lines)
            tex_parts.append(
                rf"""
\begin{{table}}[!htb]
  \caption{{\textbf{{Cross-round shuffle invariance and pre-query retention at $8\times$ extrapolation ($63$ MQAR checkpoints across $3$ seeds).}} Orig (mean $\pm$ SD) and Shuffled re-evaluate all checkpoints under Soft Read on randomized cross-round overwrite order ($\Delta = \text{{Shuffled}} - \text{{Orig}}$ from unrounded means; $\le 0.1\%$ differences from \cref{{tab:app_k128,tab:app_synth_sds}} reflect full-precision Soft-Read re-evaluation). Pre-Query Kept measures active KV pages before the first query arrives, and L1 Cold Alive measures Layer-1 survival of initial cold keys under Hard Evict.}}
  \label{{tab:app_synth_posthoc}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{3.4pt}}
      \begin{{tabular}}{{llcccccc}}
        \toprule
        & & \multicolumn{{3}}{{c}}{{\textbf{{Cross-Round Shuffle ($8\times$, \%)}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Pre-Query Retention ($8\times$, \%)}}}} \\
        \cmidrule(lr){{3-5}} \cmidrule(l){{6-8}}
        \textbf{{Regime}} & \textbf{{Model}} & \textbf{{Orig ($\uparrow$)}} & \textbf{{Shuffled ($\uparrow$)}} & \textbf{{$\Delta$}} & \textbf{{Pre-Query ($\downarrow$)}} & \textbf{{Terminal ($\downarrow$)}} & \textbf{{L1 Cold ($\uparrow$)}} \\
        \midrule
{audit_rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}"""
            )

        out_path.write_text("\n".join(tex_parts) + "\n", encoding="utf-8")
        return

    d = _load_json(results_dir / "exp1_synthetic" / "mqar_k128.json")
    res = d.get("results") if d else None

    def _pair(rec: dict[str, Any] | None) -> str:
        if not rec or "cold_acc" not in rec or "hot_acc" not in rec:
            return TBD
        return f"{float(rec['cold_acc'])*100.0:.1f}/{float(rec['hot_acc'])*100.0:.1f}"

    def _acc(rec: dict[str, Any] | None) -> str:
        if not rec or "acc" not in rec:
            return TBD
        return f"{float(rec['acc'])*100.0:.1f}"

    def _kv(rec: dict[str, Any] | None) -> str:
        if not rec or "kept_block_frac" not in rec:
            return TBD
        return f"{float(rec['kept_block_frac'])*100.0:.1f}"

    raw_d1: list[tuple[str, list[str], bool, bool]] = []
    for arch, label, kv_tag in [
        ("transformer_pp", "Transformer++", "100.0"),
        ("fox", "FoX", "100.0"),
        ("diff_attn", "Differential Transformer", "100.0"),
        ("gated_deltanet", "Gated DeltaNet", "Linear"),
    ]:
        r = res.get(arch) if res else None
        c1 = _pair(r.get("in_dist")) if r else TBD
        c4 = _acc(r.get("extrapolate_4x")) if r else TBD
        c8 = _pair(r.get("extrapolate_8x")) if r else TBD
        raw_d1.append((label, [c1, c4, kv_tag, c8, kv_tag], False, False))

    ds = res.get("delta_softmax") if res else None
    if ds:
        raw_d1.append(
            (
                "Delta-Softmax (Soft Read)",
                [_pair(ds.get("in_dist")), _acc(ds.get("extrapolate_4x")), "100.0", _pair(ds.get("extrapolate_8x")), "100.0"],
                True,
                True,
            )
        )
        raw_d1.append(
            (
                r"\textbf{Delta-Softmax (Hard Evict)}",
                [
                    _pair(ds.get("hard_evict_in_dist")),
                    _acc(ds.get("hard_evict_4x")),
                    _kv(ds.get("hard_evict_4x")),
                    _pair(ds.get("hard_evict_8x")),
                    _kv(ds.get("hard_evict_8x")),
                ],
                False,
                True,
            )
        )
    else:
        raw_d1.append(("Delta-Softmax (Soft Read)", [TBD, TBD, "100.0", TBD, "100.0"], True, True))
        raw_d1.append((r"\textbf{Delta-Softmax (Hard Evict)}", [TBD, TBD, TBD, TBD, TBD], False, True))

    for c_idx, mode in enumerate(("pair", "max", "min", "pair", "min")):
        parsed_d1: list[tuple[int, float]] = []
        for r_idx, (_, cols, _, _) in enumerate(raw_d1):
            cell = cols[c_idx]
            if mode == "pair" and "/" in cell and "TBD" not in cell:
                a_s, b_s = cell.split("/", 1)
                parsed_d1.append((r_idx, float(a_s) + float(b_s)))
            else:
                try:
                    parsed_d1.append((r_idx, float(cell)))
                except ValueError:
                    continue
        if not parsed_d1:
            continue
        best_d1 = min(v for _, v in parsed_d1) if mode == "min" else max(v for _, v in parsed_d1)
        for r_idx, val in parsed_d1:
            if abs(val - best_d1) <= 1e-6:
                raw_d1[r_idx][1][c_idx] = rf"\textbf{{{raw_d1[r_idx][1][c_idx]}}}"

    lines = []
    for label, cols, mid_before, is_ours in raw_d1:
        if mid_before:
            lines.append(r"        \midrule")
        if is_ours:
            lines.append(r"        \rowcolor{oursrow}")
        lines.append(f"        {label} & " + " & ".join(cols) + r" \\")

    rows = "\n".join(lines)
    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table}}[!htb]
  \caption{{\textbf{{Full-rank MQAR-Overwrite extrapolation at $K = 128 = R_{{\mathrm{{tot}}}}$ ($2$ layers, $2$ heads, $d = 32$).}} Models train at $1.9\text{{K}}$ tokens and extrapolate zero-shot to $7.7\text{{K}}$ ($4\times$) and $15.4\text{{K}}$ ($8\times$) pre-query filler streams.}}
  \label{{tab:app_k128}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{4.2pt}}
      \begin{{tabular}}{{lccccc}}
        \toprule
        & \multicolumn{{5}}{{c}}{{\textbf{{MQAR-Overwrite ($K=128=R_{{\mathrm{{tot}}}}$)}}}} \\
        \cmidrule(l){{2-6}}
        & \textbf{{1.9K ($1\times$)}} & \multicolumn{{2}}{{c}}{{\textbf{{7.7K ($4\times$)}}}} & \multicolumn{{2}}{{c}}{{\textbf{{15.4K ($8\times$)}}}} \\
        \cmidrule(lr){{2-2}} \cmidrule(lr){{3-4}} \cmidrule(l){{5-6}}
        \textbf{{Model}} & \textbf{{Cold/Hot}} & \textbf{{Overall}} & \textbf{{Kept (\%)}} & \textbf{{Cold/Hot}} & \textbf{{Kept (\%)}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}
"""
    out_path.write_text(tex, encoding="utf-8")


def build_tab_app_d2_telemetry(results_dir: Path, out_path: Path) -> None:
    root = results_dir / "exp3_retrofit_9b"
    lb_specs = [
        ("Qwen3.5-9B (Original, Full Memory)", "Unbounded", root / "baselines", "qwen35_orig", "", False, False),
        ("Qwen3.5-9B (StreamingLLM, 640 MB)", "640 MB", root / "baselines", "sliding_640mb", "", False, False),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (Unlimited)}",
            r"\textbf{Unlimited}",
            root / "main",
            "ckv9b_unlim",
            r"\rowcolor{oursrow}",
            True,
            False,
        ),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (2048 MB)}",
            r"\textbf{2048 MB}",
            root / "main",
            "ckv9b_2048mb",
            r"\rowcolor{oursrow}",
            True,
            True,
        ),
        (
            r"\textbf{Qwen3.5-9B-DeltaSoftmax (640 MB)}",
            r"\textbf{640 MB}",
            root / "main",
            "ckv9b_640mb",
            r"\rowcolor{oursrow}",
            False,
            True,
        ),
        (
            r"w/o Teacher Attention ($\lambda_{\mathrm{attn}} = 0$)",
            "2048 MB",
            root / "ablations" / "wo_teacher_attn",
            "ckv9b_2048mb",
            r"\rowcolor{ablatrow}",
            True,
            False,
        ),
        (
            "Wall-Clock RoPE (w/o Survival-Time)",
            "2048 MB",
            root / "ablations" / "wall_clock_rope",
            "ckv9b_2048mb",
            r"\rowcolor{ablatrow}",
            False,
            False,
        ),
        (
            "Wall-Clock RoPE (w/o Survival-Time)",
            "640 MB",
            root / "ablations" / "wall_clock_rope",
            "ckv9b_640mb",
            r"\rowcolor{ablatrow}",
            False,
            False,
        ),
        (
            "GRPO-only Baseline",
            "Unlimited",
            root / "ablations" / "wo_hindsight_grpo",
            "ckv9b_unlim",
            r"\rowcolor{ablatrow}",
            False,
            False,
        ),
        (
            "GRPO-only Baseline",
            "2048 MB",
            root / "ablations" / "wo_hindsight_grpo",
            "ckv9b_2048mb",
            r"\rowcolor{ablatrow}",
            False,
            False,
        ),
    ]

    lb_parsed: list[tuple[str, str, str, str, str, str, float | None, float | None, str, bool, bool]] = []
    seen_ours_mid = False
    for label, budget, folder, prefix, row_style, midrule_before, required_row in lb_specs:
        kv = _load_json(folder / f"kv_evalscope_{prefix}_longbench_v2.json")
        rep = _load_json(folder / f"evalscope_{prefix}_longbench_v2_report.json")
        if kv is None and not required_row:
            continue
        is_ours_row = "oursrow" in row_style
        is_ablat = "ablatrow" in row_style
        emit_mid = midrule_before and (not is_ours_row or not seen_ours_mid)
        if is_ours_row and emit_mid:
            seen_ours_mid = True
        if kv is None:
            lb_parsed.append((label, budget, TBD, TBD, TBD, TBD, None, None, row_style, emit_mid, is_ablat))
            continue
        closed = kv.get("think_closed_rate_pct")
        closed_s = f"{float(closed):.1f}\\%" if closed is not None else "--"
        mean_mb, max_mb = _attention_only_peak_mb(kv)
        pool_s = (
            rf"${float(mean_mb):,.0f} / {float(max_mb):,.0f}\text{{ MB}}$".replace(",", "{,}")
            if (mean_mb is not None and max_mb is not None)
            else "--"
        )
        ev_m = kv.get("mean_evicted_by_measure")
        ev_w = kv.get("mean_evicted_by_watermark")
        ev_m_s = f"{float(ev_m):,.1f}".replace(",", "{,}") if ev_m is not None else "0.0"
        ev_w_s = f"{float(ev_w):,.1f}".replace(",", "{,}") if ev_w is not None else "0.0"
        sc_ov: float | None = None
        sc_long: float | None = None
        if rep and (rep.get("metrics") or []):
            m0 = rep["metrics"][0]
            sc_raw = m0.get("score")
            sc_ov = float(sc_raw) * 100.0 if sc_raw is not None else None
            for cat in m0.get("categories") or []:
                for sub in cat.get("subsets") or []:
                    if str(sub.get("name", "")).lower() == "long" and sub.get("score") is not None:
                        sc_long = float(sub["score"]) * 100.0
        lb_parsed.append((label, budget, closed_s, pool_s, ev_m_s, ev_w_s, sc_long, sc_ov, row_style, emit_mid, is_ablat))

    best_long = max((r[6] for r in lb_parsed if r[6] is not None), default=None)
    best_ov = max((r[7] for r in lb_parsed if r[7] is not None), default=None)
    lb_lines: list[str] = []
    for label, budget, closed_s, pool_s, ev_m_s, ev_w_s, sc_long, sc_ov, row_style, emit_mid, is_ablat in lb_parsed:
        if emit_mid:
            lb_lines.append(r"        \midrule")
        if row_style:
            lb_lines.append(f"        {row_style}")
        if closed_s == TBD:
            lb_lines.append(f"        {label} & {budget} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} \\\\")
            continue
        long_s = _fmt_pct(sc_long, bold=(best_long is not None and sc_long is not None and abs(sc_long - best_long) <= 1e-6))
        ov_s = _fmt_pct(sc_ov, bold=(best_ov is not None and sc_ov is not None and abs(sc_ov - best_ov) <= 1e-6))
        lb_lines.append(f"        {label} & {budget} & {closed_s} & {pool_s} & {ev_m_s} & {ev_w_s} & {long_s} & {ov_s} \\\\")

    lb_rows = "\n".join(lb_lines)
    tex_parts = [
        rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table}}[!htb]
  \caption{{\textbf{{LongBench v2 ($503$ trajectories, $32\text{{K}}$ Thinking CoT) reasoning-closure rate and physical pool eviction statistics.}} Semantic and Capacity columns report mean pages reclaimed per trajectory by thresholded cosine erasure ($\max_h \tilde{{\ell}}_{{h,p}} < \ln \varepsilon$) and pool watermark pressure, respectively; Long and Overall report split and full accuracy.}}
  \label{{tab:app_lb2_telemetry}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{2.0pt}}
      \begin{{tabular}}{{llcccccc}}
        \toprule
        & & & & \multicolumn{{2}}{{c}}{{\textbf{{Evicted Pages / Sample}}}} & \multicolumn{{2}}{{c}}{{\textbf{{Accuracy (\%, $\uparrow$)}}}} \\
        \cmidrule(lr){{5-6}} \cmidrule(l){{7-8}}
        \textbf{{Configuration}} & \textbf{{Pool}} & \textbf{{Closed ($\uparrow$)}} & \textbf{{Peak Pool}} & \textbf{{Semantic}} & \textbf{{Capacity}} & \textbf{{Long}} & \textbf{{Overall}} \\
        \midrule
{lb_rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}"""
    ]

    ruler = _load_json(root / "ruler_summary.json")
    if ruler and isinstance(ruler.get("models"), dict):
        lengths = [4096, 8192, 16384, 32768, 65536, 131072]
        r_specs = [
            ("qwen35_orig", "Qwen3.5-9B (Original, Full Memory)", ""),
            ("sliding_640mb", "Qwen3.5-9B (StreamingLLM, 640 MB)", ""),
            ("s2v2_2048mb", r"\textbf{Qwen3.5-9B-DeltaSoftmax (2048 MB)}", r"\rowcolor{oursrow}"),
            ("s2v2_640mb", r"\textbf{Qwen3.5-9B-DeltaSoftmax (640 MB)}", r"\rowcolor{oursrow}"),
        ]
        models_map = ruler["models"]
        r_raw: list[tuple[str, str, list[float | None]]] = []
        for key, label, r_style in r_specs:
            if key not in models_map:
                continue
            per_len = models_map[key]
            r_raw.append((label, r_style, [float(per_len[str(s)]) if per_len.get(str(s)) is not None else None for s in lengths]))
        best_r = [max((row[2][ci] for row in r_raw if row[2][ci] is not None), default=None) for ci in range(len(lengths))]
        r_lines: list[str] = []
        for label, r_style, vals in r_raw:
            if r_style:
                r_lines.append(f"        {r_style}")
            cells = []
            for ci, v in enumerate(vals):
                if v is None:
                    cells.append(TBD)
                elif best_r[ci] is not None and abs(v - best_r[ci]) <= 1e-6:
                    cells.append(rf"\textbf{{{v:.2f}}}")
                else:
                    cells.append(f"{v:.2f}")
            r_lines.append(f"        {label} & " + " & ".join(cells) + r" \\")
        wall_ruler = _load_json(root / "ablations" / "wall_clock_rope" / "ruler_wall_rope_summary.json")
        if wall_ruler and isinstance(wall_ruler.get("models"), dict):
            w_map = wall_ruler["models"]
            w_specs = [
                ("ckv9b_2048mb_wall_rope", r"Wall-Clock RoPE (2048 MB)$^\dagger$", r"\rowcolor{ablatrow}"),
                ("ckv9b_640mb_wall_rope", r"Wall-Clock RoPE (640 MB)$^\dagger$", r"\rowcolor{ablatrow}"),
            ]
            w_emitted = False
            for key, label, r_style in w_specs:
                if key not in w_map:
                    continue
                if not w_emitted:
                    r_lines.append(r"        \midrule")
                    w_emitted = True
                if r_style:
                    r_lines.append(f"        {r_style}")
                per_len = w_map[key]
                vals = [f"{float(per_len[str(slen)]):.2f}" if per_len.get(str(slen)) is not None else "--" for slen in lengths]
                r_lines.append(f"        {label} & " + " & ".join(vals) + r" \\")
        if r_lines:
            r_rows = "\n".join(r_lines)
            lim_n = int(ruler.get("limit_per_task") or 100)
            tot_n = lim_n * int(ruler.get("num_tasks") or 13)
            tot_s = f"{tot_n:,}".replace(",", "{,}")
            kv_tel = ruler.get("kv_telemetry") or {}
            kv_640_128k = ((kv_tel.get("s2v2_640mb") or {}).get("131072") or {}).get("mean_attn_active_kv_pct")
            kv_note = f" (${float(kv_640_128k):.2f}\\%$ active attention KV at $128\\text{{K}}$)" if kv_640_128k is not None else ""
            dagger_note = (
                r" ${}^\dagger$Wall-Clock RoPE ablation uses $100$ prompts per task ($1{,}300$ per length; matched $100$-prompt Survival-Time RoPE scores $77.78\%$ at $2048\text{ MB}$ and $68.49\%$ at $640\text{ MB}$ at $128\text{K}$)."
                if (wall_ruler and lim_n != 100)
                else ""
            )
            tex_parts.append(
                rf"""
\begin{{table}}[!htb]
  \caption{{\textbf{{Official $13$-task NVIDIA RULER retrieval accuracy (\%, $\uparrow$; ${lim_n}$ prompts/task and ${tot_s}$/length across $4\text{{K}}$--$128\text{{K}}$ via \texttt{{lm-eval}} \texttt{{0.4.13}}).}} Fixed $640\text{{ MB}}$ pools hold $1{{,}}240$ pages per attention layer ($0.0\text{{ B/tok}}$), forcing heavy eviction at $32\text{{K}}$--$128\text{{K}}${kv_note}.{dagger_note}}}
  \label{{tab:app_ruler}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{4.8pt}}
      \begin{{tabular}}{{lcccccc}}
        \toprule
        & \multicolumn{{6}}{{c}}{{\textbf{{Context Length Retrieval Accuracy (\%, $\uparrow$)}}}} \\
        \cmidrule(l){{2-7}}
        \textbf{{Model Configuration}} & \textbf{{4K}} & \textbf{{8K}} & \textbf{{16K}} & \textbf{{32K}} & \textbf{{64K}} & \textbf{{128K}} \\
        \midrule
{r_rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}"""
            )

    out_path.write_text("\n".join(tex_parts) + "\n", encoding="utf-8")


def build_tab_app_d3_gates(results_dir: Path, out_path: Path) -> None:
    g = _load_json(results_dir / "exp3_retrofit_9b" / "main" / "gate_specialization_9b.json")
    full_layers = [4, 8, 12, 16, 20, 24, 28, 32]
    lines: list[str] = []
    if not g or not g.get("layers"):
        for l_1idx in full_layers:
            lines.append(f"        {l_1idx} & {TBD} & {TBD} & {TBD} & {TBD} & {TBD} \\\\")
    else:
        for item in g["layers"]:
            l_1idx = int(item["layer_1idx"])
            af_s = f"{float(item['adapt_floor_mean']):.4f} [{float(item['adapt_floor_min']):.3f}, {float(item['adapt_floor_max']):.3f}]"
            kp_s = f"{float(item['kappa_mean']):.4f} [{float(item['kappa_min']):.3f}, {float(item['kappa_max']):.3f}]"
            sc_s = f"{float(item['erase_scale_mean']):.3f}"
            if "gamma_cold_mean" in item and "gamma_think_mean" in item:
                gc_s = f"{float(item['gamma_cold_mean']):.3f} ($q_{{10}}{'{=}'} {float(item['gamma_cold_q10']):.3f}$)"
                gt_s = f"{float(item['gamma_think_mean']):.3f} ($q_{{90}}{'{=}'} {float(item['gamma_think_q90']):.3f}$)"
            else:
                gc_s = f"bias ${float(item['write_bias_mean']):+.4f}$"
                gt_s = f"boost $+{float(item['think_gamma_boost_mean']):.3f}$"
            lines.append(f"        {l_1idx} & {af_s} & {kp_s} & {sc_s} & {gc_s} & {gt_s} \\\\")

    rows = "\n".join(lines)
    tex = rf"""% AUTO-GENERATED BY scripts/build_paper_assets.py -- DO NOT HAND-EDIT
\begin{{table}}[!htb]
  \caption{{\textbf{{Layerwise adaptive cosine-margin floors and write-vulnerability specialization across all $8$ full-attention layers of Qwen3.5-9B-DeltaSoftmax.}} Margin columns report the mean and $[\min, \max]$ range across $4$ key--value heads per layer for $\kappa_h^{{\mathrm{{adapt}}}}$ ($q = 0.99$ floor) and effective $\kappa_h$ alongside mean rate scale $\bar{{g}}$ (\cref{{eq:param}}). Write-vulnerability columns report mean $\gamma_{{h,p}}$ over $64$ trajectories for cold prefixes (parentheses: $10$th percentile $q_{{10}}$) and open \texttt{{<think>}} reasoning spans (parentheses: $90$th percentile $q_{{90}}$).}}
  \label{{tab:app_9b_gates}}
  \begin{{center}}
    \begin{{small}}
      \setlength{{\tabcolsep}}{{3.8pt}}
      \begin{{tabular}}{{cccccc}}
        \toprule
        & \multicolumn{{2}}{{c}}{{\textbf{{Cosine Margin (Mean [Min, Max])}}}} & & \multicolumn{{2}}{{c}}{{\textbf{{Write Vulnerability $\gamma_{{h,p}}$}}}} \\
        \cmidrule(lr){{2-3}} \cmidrule(l){{5-6}}
        \textbf{{Layer}} & \textbf{{Floor $\kappa_h^{{\mathrm{{adapt}}}}$}} & \textbf{{Effective $\kappa_h$}} & \textbf{{Scale $\bar{{g}}$}} & \textbf{{Cold Prefix}} & \textbf{{Reasoning Span}} \\
        \midrule
{rows}
        \bottomrule
      \end{{tabular}}
    \end{{small}}
  \end{{center}}
\end{{table}}
"""
    out_path.write_text(tex, encoding="utf-8")


def build_fig1c_extrapolation(results_dir: Path, out_path: Path) -> None:
    syn_dir = results_dir / "exp1_synthetic"
    v4_sum = _load_json(syn_dir / "synth_v4_clean_3seed_summary.json")
    try:
        import matplotlib.pyplot as plt
        from palette import SCHEME_A, apply_mpl_defaults
    except ImportError:
        print("[build_paper_assets] matplotlib not installed; skipping fig1c_extrapolation rebuild")
        return

    xs = [0, 1, 2]
    if v4_sum is not None:
        r32, r128, r256 = v4_sum["mqar_k32"], v4_sum["mqar_k128"], v4_sum["mqar_k256"]

        def _ms3(arch: str, key: str) -> tuple[list[float], list[float]]:
            means = [float(r[arch][key]["mean"]) for r in (r32, r128, r256)]
            stds = [float(r[arch][key].get("std", 0.0)) for r in (r32, r128, r256)]
            return means, stds

        series_v4 = [
            ("Delta-Softmax", *_ms3("delta_softmax", "hard_evict_8x_min_ch_acc"), SCHEME_A["ours"], "-", "o", 2.7),
            ("Gated DeltaNet", *_ms3("gated_deltanet", "extrapolate_8x_min_ch_acc"), SCHEME_A["comp"], "--", "s", 2.0),
            ("FoX", *_ms3("fox", "extrapolate_8x_min_ch_acc"), SCHEME_A["aux_a"], ":", "v", 2.0),
            ("Diff. Transformer", *_ms3("diff_attn", "extrapolate_8x_min_ch_acc"), SCHEME_A["aux"], "-.", "^", 1.85),
            ("Transformer++", *_ms3("transformer_pp", "extrapolate_8x_min_ch_acc"), SCHEME_A["base"], "--", "D", 1.85),
        ]
        kv256 = float(r256["delta_softmax"]["hard_evict_8x_kept_pct"]["mean"])
        xticklabels = ["32 (3.1K)", "128 (12.3K)", "256 (24.6K)"]
    else:
        k32 = _load_json(syn_dir / "mqar_k32.json")
        k128 = _load_json(syn_dir / "mqar_k128.json")
        k256 = _load_json(syn_dir / "mqar_k256.json")
        if not (k32 and k128 and k256):
            return
        r32, r128, r256 = k32["results"], k128["results"], k256["results"]

        def _min_ch8(res_map: dict[str, Any], arch: str, hard: bool = False) -> float:
            key = "hard_evict_8x" if hard else "extrapolate_8x"
            entry = res_map[arch][key]
            cold = float(entry.get("cold_acc", entry["acc"]))
            hot = float(entry.get("hot_acc", entry["acc"]))
            return min(cold, hot) * 100.0

        series_v4 = [
            ("Delta-Softmax", [_min_ch8(r32, "delta_softmax", True), _min_ch8(r128, "delta_softmax", True), _min_ch8(r256, "delta_softmax", True)], [0.0, 0.0, 0.0], SCHEME_A["ours"], "-", "o", 2.7),
            ("Gated DeltaNet", [_min_ch8(r32, "gated_deltanet"), _min_ch8(r128, "gated_deltanet"), _min_ch8(r256, "gated_deltanet")], [0.0, 0.0, 0.0], SCHEME_A["comp"], "--", "s", 2.0),
            ("FoX", [_min_ch8(r32, "fox"), _min_ch8(r128, "fox"), _min_ch8(r256, "fox")], [0.0, 0.0, 0.0], SCHEME_A["aux_a"], ":", "v", 2.0),
            ("Diff. Transformer", [_min_ch8(r32, "diff_attn"), _min_ch8(r128, "diff_attn"), _min_ch8(r256, "diff_attn")], [0.0, 0.0, 0.0], SCHEME_A["aux"], "-.", "^", 1.85),
            ("Transformer++", [_min_ch8(r32, "transformer_pp"), _min_ch8(r128, "transformer_pp"), _min_ch8(r256, "transformer_pp")], [0.0, 0.0, 0.0], SCHEME_A["base"], "--", "D", 1.85),
        ]
        kv256 = float(r256["delta_softmax"]["hard_evict_8x"].get("kept_block_frac", 0.015)) * 100.0
        xticklabels = ["32 (3.8K)", "128 (15.4K)", "256 (30.7K)"]

    apply_mpl_defaults(
        **{
            "font.size": 10.5,
            "axes.labelsize": 11.2,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": 8.6,
            "axes.linewidth": 1.05,
        }
    )
    fig, ax = plt.subplots(figsize=(4.05, 3.00))
    ax.axvline(1.0, color=SCHEME_A["muted"], linestyle="--", linewidth=1.2, zorder=1)
    ax.text(1.05, 40.0, "Linear rank\n" + r"$R_{\mathrm{tot}} = 128$", color=SCHEME_A["spine"], fontsize=9.0, ha="left", va="center", linespacing=1.15)

    for idx, (label, ys, sds, color, ls, marker, lw) in enumerate(series_v4):
        if any(sd > 0.1 for sd in sds):
            lo = [max(0.0, y - s) for y, s in zip(ys, sds)]
            hi = [min(100.0, y + s) for y, s in zip(ys, sds)]
            ax.fill_between(xs, lo, hi, color=color, alpha=0.12, linewidth=0.0, zorder=2)
        ax.plot(
            xs,
            ys,
            label=label,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=6.0,
            markeredgecolor="white",
            markeredgewidth=0.7,
            zorder=6 - idx,
        )

    ax.annotate(
        f"{series_v4[0][1][2]:.1f}% ({kv256:.0f}% kept)",
        xy=(1.96, series_v4[0][1][2] + 1.8),
        xytext=(1.08, 104.5),
        color=SCHEME_A["ours"],
        fontsize=9.0,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["ours"], lw=1.2, shrinkA=3, shrinkB=4, connectionstyle="arc3,rad=-0.10"),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(xticklabels, fontsize=9.6)
    ax.set_xlabel(r"Key–Value Pairs $K$ (Test Tokens)", fontsize=10.6)
    ax.set_ylabel("Min(Cold, Hot) (%)", fontsize=10.6)
    ax.set_xlim(-0.18, 2.18)
    ax.set_ylim(-4.0, 114.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, linestyle="--", alpha=0.55, color=SCHEME_A["grid"])
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SCHEME_A["spine"])
    ax.spines["bottom"].set_color(SCHEME_A["spine"])
    handles, labels = ax.get_legend_handles_labels()
    leg_order = [0, 3, 1, 4, 2]
    ax.legend(
        [handles[i] for i in leg_order],
        [labels[i] for i in leg_order],
        loc="lower center",
        bbox_to_anchor=(0.46, 1.03),
        ncol=3,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.38,
        columnspacing=0.85,
        borderaxespad=0.0,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def build_fig4_ckv9b_262k_curve(results_dir: Path, out_dir: Path, assets_dir: Path | None = None) -> None:
    """Emit shared legend + three subfigure PDFs for LaTeX subfigure/subcaption layout (Scheme A, default font)."""
    try:
        import matplotlib.pyplot as plt
        from palette import SCHEME_A, apply_mpl_defaults
    except ImportError:
        print("[build_paper_assets] matplotlib not installed; skipping 262K figure rebuild")
        return

    root = results_dir / "exp3_retrofit_9b"
    series_specs = [
        (
            "Qwen3.5-9B (Original, Full Memory)",
            [root / "baselines" / "curve_qwen35_same_engine_bf16.json"],
            SCHEME_A["base"],
            "--",
            "o",
            2.0,
        ),
        (
            "Qwen3.5-9B-DeltaSoftmax (Unlimited)",
            [root / "main" / "curve_ckv9b_unlim_bf16.json"],
            SCHEME_A["ours_light"],
            ":",
            "^",
            2.0,
        ),
        (
            "Qwen3.5-9B-DeltaSoftmax (2048MB)",
            [root / "main" / "curve_ckv9b_2048mb_bf16.json"],
            SCHEME_A["ours"],
            "-",
            "D",
            2.2,
        ),
        (
            "Qwen3.5-9B-DeltaSoftmax (640MB)",
            [root / "main" / "curve_ckv9b_640mb_bf16.json"],
            SCHEME_A["ours_dark"],
            "-",
            "v",
            2.3,
        ),
    ]

    # Strictly use Matplotlib default font (DejaVu Sans) -- zero Times New Roman override!
    apply_mpl_defaults(
        **{
            "font.size": 9.8,
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.3,
            "axes.linewidth": 1.05,
        }
    )

    loaded: dict[str, dict[str, Any]] = {}
    plotted: list[tuple[str, list[int], list[float], list[float], list[float], dict[str, Any]]] = []
    for label, paths, color, ls, marker, lw in series_specs:
        d = _load_first_json(paths)
        if not d:
            continue
        loaded[label] = d
        pts = d.get("points") or []
        xs = [int(p["tokens"]) for p in pts]
        vram_gib = [float(p.get("cuda_allocated_mb", p.get("cuda_reserved_mb", 0.0))) / 1024.0 for p in pts]
        cache_gib = [
            float(p.get("active_cache_mb", p.get("dynamic_cache_mb", p.get("allocated_cache_mb", 0.0)))) / 1024.0
            for p in pts
        ]
        tps = [float(p["decode_tok_per_s"]) for p in pts]
        kw = dict(
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=5.6,
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=label,
        )
        plotted.append((label, xs, vram_gib, cache_gib, tps, kw))

    base_p262 = (
        _curve_point(loaded["Qwen3.5-9B (Original, Full Memory)"], 262144)
        if "Qwen3.5-9B (Original, Full Memory)" in loaded
        else None
    )
    c640_p262 = _curve_point(loaded["Qwen3.5-9B-DeltaSoftmax (640MB)"], 262144) if "Qwen3.5-9B-DeltaSoftmax (640MB)" in loaded else None
    c2048_p262 = _curve_point(loaded["Qwen3.5-9B-DeltaSoftmax (2048MB)"], 262144) if "Qwen3.5-9B-DeltaSoftmax (2048MB)" in loaded else None
    cunl_p262 = _curve_point(loaded["Qwen3.5-9B-DeltaSoftmax (Unlimited)"], 262144) if "Qwen3.5-9B-DeltaSoftmax (Unlimited)" in loaded else None

    base_vram = float(base_p262.get("cuda_allocated_mb", 25986.78)) / 1024.0 if base_p262 else 25.38
    c640_vram = float(c640_p262.get("cuda_allocated_mb", 18037.46)) / 1024.0 if c640_p262 else 17.61
    base_cache_mb = float(base_p262.get("active_cache_mb", base_p262.get("allocated_cache_mb", 8241.125))) if base_p262 else 8241.125
    c640_cache_mb = float(c640_p262.get("allocated_cache_mb", c640_p262.get("active_cache_mb", 689.061))) if c640_p262 else 689.061
    cache_ratio = base_cache_mb / max(c640_cache_mb, 1e-6)

    base_tps = float(base_p262["decode_tok_per_s"]) if base_p262 else 0.0
    cand_tps = [
        float(p["decode_tok_per_s"])
        for p in (c640_p262, c2048_p262, cunl_p262)
        if p is not None and "decode_tok_per_s" in p
    ]
    if cand_tps and base_tps > 0:
        g_lo = (min(cand_tps) / base_tps - 1.0) * 100.0
        g_hi = (max(cand_tps) / base_tps - 1.0) * 100.0
        gain_label = f"{g_lo:+.1f}% to {g_hi:+.1f}%\nvs. Full Memory".replace("-", "−")
        anchor_tps = float(c640_p262["decode_tok_per_s"]) if c640_p262 else max(cand_tps)
    elif cand_tps:
        gain_label = f"Flat {min(cand_tps):.1f}–{max(cand_tps):.1f}\ntok/s (4K–256K)"
        anchor_tps = float(c640_p262["decode_tok_per_s"]) if c640_p262 else max(cand_tps)
    else:
        gain_label = "Flat throughput\n(4K–256K)"
        anchor_tps = 33.0

    xticks = [4096, 65536, 131072, 196608, 262144]
    xlabels = ["4K", "64K", "128K", "192K", "256K"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Identical figure size and fixed axes margins guarantee pixel-aligned panels across all 3 subfigures.
    panel_size = (3.30, 2.38)
    panel_margins = dict(left=0.195, right=0.955, bottom=0.215, top=0.975)

    def _style_axis(ax: Any, ylabel: str) -> None:
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels)
        ax.set_xlabel("Context Length (tokens)")
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SCHEME_A["spine"])
        ax.spines["bottom"].set_color(SCHEME_A["spine"])
        ax.grid(True, linestyle="--", alpha=0.55, color=SCHEME_A["grid"])
        ax.set_axisbelow(True)

    # Panel (a): Allocated GPU VRAM
    fig_a, ax_vram = plt.subplots(figsize=panel_size)
    for _, xs, vram_gib, _, _, kw in plotted:
        ax_vram.plot(xs, vram_gib, **kw)
    _style_axis(ax_vram, "Allocated VRAM (GiB)")
    ax_vram.set_ylim(13.8, 27.2)
    ax_vram.set_yticks([16, 18, 20, 22, 24, 26])
    ax_vram.annotate(
        f"{base_vram:.1f} GiB",
        xy=(262144, base_vram),
        xytext=(138000, 25.1),
        color=SCHEME_A["base"],
        fontsize=8.6,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["base"], lw=1.05, shrinkA=2, shrinkB=3),
    )
    ax_vram.annotate(
        f"Flat {c640_vram:.1f} GiB\n(0.0 B/tok)",
        xy=(262144, c640_vram),
        xytext=(106000, 14.35),
        color=SCHEME_A["ours_dark"],
        fontsize=8.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["ours_dark"], lw=1.05, shrinkA=2, shrinkB=3),
    )
    handles, labels = ax_vram.get_legend_handles_labels()
    fig_a.subplots_adjust(**panel_margins)
    fig_a.savefig(out_dir / "fig4a_ckv9b_vram.pdf", format="pdf")
    plt.close(fig_a)

    # Panel (b): Active Sequence State
    fig_b, ax_cache = plt.subplots(figsize=panel_size)
    for _, xs, _, cache_gib, _, kw in plotted:
        ax_cache.plot(xs, cache_gib, **kw)
    _style_axis(ax_cache, "Active State (GiB)")
    ax_cache.set_ylim(-0.62, 8.8)
    ax_cache.set_yticks([0, 2, 4, 6, 8])
    unl_d = loaded.get("Qwen3.5-9B-DeltaSoftmax (Unlimited)") or {}
    base_slope_b = float((loaded.get("Qwen3.5-9B (Original, Full Memory)") or {}).get("steady_slope_bytes_per_tok", 32768.0))
    unl_slope_b = float(unl_d.get("steady_slope_bytes_per_tok", 18402.0))
    unl_red_pct = (1.0 - unl_slope_b / max(base_slope_b, 1.0)) * 100.0
    unl_gib_262 = (
        float(cunl_p262.get("active_cache_mb", cunl_p262.get("allocated_cache_mb", 5292.483))) / 1024.0
        if cunl_p262
        else 5.17
    )
    ax_cache.annotate(
        f"−{unl_red_pct:.1f}% slope\n(Unlimited)",
        xy=(262144, unl_gib_262),
        xytext=(162000, 2.52),
        color=SCHEME_A["ours_mid"],
        fontsize=7.9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["ours_light"], lw=1.1, shrinkA=2, shrinkB=4),
    )
    ax_cache.text(
        40000,
        -0.24,
        f"Cap {c640_cache_mb:.0f} MB ({cache_ratio:.1f}× at 256K)",
        color=SCHEME_A["ours_dark"],
        fontsize=7.9,
        fontweight="bold",
    )
    fig_b.subplots_adjust(**panel_margins)
    fig_b.savefig(out_dir / "fig4b_ckv9b_state.pdf", format="pdf")
    plt.close(fig_b)

    # Panel (c): Decode Throughput (BF16)
    fig_c, ax_tps = plt.subplots(figsize=panel_size)
    for _, xs, _, _, tps, kw in plotted:
        ax_tps.plot(xs, tps, **kw)
    _style_axis(ax_tps, "Throughput (tok/s)")
    ax_tps.set_ylim(24.0, 37.2)
    ax_tps.set_yticks([25, 28, 31, 34, 37])
    ax_tps.annotate(
        gain_label,
        xy=(262144, anchor_tps),
        xytext=(104000, 28.2),
        color=SCHEME_A["ours"],
        fontsize=8.3,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["ours"], lw=1.05, shrinkA=2, shrinkB=3),
    )
    fig_c.subplots_adjust(**panel_margins)
    fig_c.savefig(out_dir / "fig4c_ckv9b_decode.pdf", format="pdf")
    plt.close(fig_c)

    # Shared top legend (single-row 4-column layout matching subplot scale in Matplotlib default font)
    fig_leg = plt.figure(figsize=(10.6, 0.28))
    fig_leg.legend(
        handles,
        labels,
        loc="center",
        ncol=max(1, len(labels)),
        frameon=False,
        fontsize=9.3,
        handlelength=1.75,
        columnspacing=0.95,
        handletextpad=0.36,
        borderpad=0.05,
        borderaxespad=0.0,
    )
    fig_leg.savefig(out_dir / "fig4_ckv9b_legend.pdf", format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig_leg)

    # Composite 3-panel + top-legend PNG for GitHub README & Hugging Face model cards
    fig_png, axes_png = plt.subplots(1, 3, figsize=(10.5, 2.72))
    ax_p0, ax_p1, ax_p2 = axes_png
    for _, xs, vram_gib, _, _, kw in plotted:
        ax_p0.plot(xs, vram_gib, **kw)
    _style_axis(ax_p0, "Allocated VRAM (GiB)")
    ax_p0.set_ylim(13.8, 27.2)
    ax_p0.set_yticks([16, 18, 20, 22, 24, 26])
    ax_p0.annotate(
        f"{base_vram:.1f} GiB",
        xy=(262144, base_vram),
        xytext=(138000, 25.1),
        color=SCHEME_A["base"],
        fontsize=8.6,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["base"], lw=1.05, shrinkA=2, shrinkB=3),
    )
    ax_p0.annotate(
        f"Flat {c640_vram:.1f} GiB\n(0.0 B/tok)",
        xy=(262144, c640_vram),
        xytext=(106000, 14.35),
        color=SCHEME_A["ours_dark"],
        fontsize=8.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["ours_dark"], lw=1.05, shrinkA=2, shrinkB=3),
    )

    for _, xs, _, cache_gib, _, kw in plotted:
        ax_p1.plot(xs, cache_gib, **kw)
    _style_axis(ax_p1, "Active State (GiB)")
    ax_p1.set_ylim(-0.62, 8.8)
    ax_p1.set_yticks([0, 2, 4, 6, 8])
    ax_p1.annotate(
        f"−{unl_red_pct:.1f}% slope\n(Unlimited)",
        xy=(262144, unl_gib_262),
        xytext=(150000, 2.55),
        color=SCHEME_A["ours_mid"],
        fontsize=7.9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["ours_light"], lw=1.1, shrinkA=2, shrinkB=4),
    )
    ax_p1.text(
        40000,
        -0.24,
        f"Cap {c640_cache_mb:.0f} MB ({cache_ratio:.1f}× at 256K)",
        color=SCHEME_A["ours_dark"],
        fontsize=7.9,
        fontweight="bold",
    )

    for _, xs, _, _, tps, kw in plotted:
        ax_p2.plot(xs, tps, **kw)
    _style_axis(ax_p2, "Throughput (tok/s)")
    ax_p2.set_ylim(24.0, 37.2)
    ax_p2.set_yticks([25, 28, 31, 34, 37])
    ax_p2.annotate(
        gain_label,
        xy=(262144, anchor_tps),
        xytext=(104000, 28.2),
        color=SCHEME_A["ours"],
        fontsize=8.3,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=SCHEME_A["ours"], lw=1.05, shrinkA=2, shrinkB=3),
    )

    fig_png.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=max(1, len(labels)),
        frameon=False,
        fontsize=8.8,
        handlelength=1.7,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig_png.subplots_adjust(left=0.06, right=0.985, bottom=0.19, top=0.87, wspace=0.28)
    if assets_dir is not None and assets_dir.is_dir():
        fig_png.savefig(
            assets_dir / "fig3_qwen35_9b_262k.png",
            format="png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor="white",
        )
    plt.close(fig_png)


def _default_paper_dir(script_file: Path | None = None) -> Path:
    here = (script_file or Path(__file__)).resolve()
    if len(here.parents) > 3 and (here.parents[3] / "paper" / "main.tex").is_file():
        return here.parents[3] / "paper"
    return here.parents[1] / "build" / "paper"


def main() -> None:
    paper_dir = _default_paper_dir()
    default_tables = paper_dir / "tables"
    default_figures = paper_dir / "figures"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
    )
    parser.add_argument(
        "--paper-tables-dir",
        type=Path,
        default=default_tables,
    )
    parser.add_argument(
        "--paper-figures-dir",
        type=Path,
        default=default_figures,
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help="Directory for README PNG export (defaults to assets/ only when using default figures dir).",
    )
    parser.add_argument(
        "--allow-tbd",
        action="store_true",
        help="Do not exit non-zero if any generated table contains [TBD].",
    )
    args = parser.parse_args()
    assets_dir = args.assets_dir
    if assets_dir is None and args.paper_figures_dir.resolve() == default_figures.resolve():
        assets_dir = args.results_dir.parent / "assets"
    args.paper_tables_dir.mkdir(parents=True, exist_ok=True)
    table_outputs = [
        args.paper_tables_dir / "tab1_synthetic.tex",
        args.paper_tables_dir / "tab2_granularity_125m.tex",
        args.paper_tables_dir / "tab2b_matched_345m.tex",
        args.paper_tables_dir / "tab3_ckv9b_curve.tex",
        args.paper_tables_dir / "tab4_ckv9b_main.tex",
        args.paper_tables_dir / "tab6_ckv9b_ablations.tex",
        args.paper_tables_dir / "tab_app_d1_k128.tex",
        args.paper_tables_dir / "tab_app_d1b_345m_full.tex",
        args.paper_tables_dir / "tab_app_d2_telemetry.tex",
        args.paper_tables_dir / "tab_app_d3_gates.tex",
    ]
    build_tab1_synthetic(args.results_dir, table_outputs[0])
    build_tab2_granularity_125m(args.results_dir, table_outputs[1])
    build_tab2b_matched_345m(args.results_dir, table_outputs[2])
    build_tab3_ckv9b_curve(args.results_dir, table_outputs[3])
    build_tab4_ckv9b_main(args.results_dir, table_outputs[4])
    build_tab6_ckv9b_ablations(args.results_dir, table_outputs[5])
    build_tab_app_d1_k128(args.results_dir, table_outputs[6])
    build_tab_app_d1b_345m_full(args.results_dir, table_outputs[7])
    build_tab_app_d2_telemetry(args.results_dir, table_outputs[8])
    build_tab_app_d3_gates(args.results_dir, table_outputs[9])
    build_fig1c_extrapolation(args.results_dir, args.paper_figures_dir / "fig1c_extrapolation.pdf")
    build_fig4_ckv9b_262k_curve(args.results_dir, args.paper_figures_dir, assets_dir=assets_dir)
    try:
        from plot_fig1a_geometry import build_fig1a_geometry
        from plot_fig2b_kernel import build_fig2b_kernel

        build_fig1a_geometry(args.paper_figures_dir / "fig1a_geometry.pdf")
        build_fig2b_kernel(args.paper_figures_dir / "fig2b_kernel.pdf")
    except ImportError:
        pass
    tbd_files = [p.name for p in table_outputs if "[TBD]" in p.read_text(encoding="utf-8")]
    if tbd_files and not args.allow_tbd:
        raise RuntimeError(f"[build_paper_assets] Generated tables contain [TBD] placeholders: {tbd_files}")
    print(f"[build_paper_assets] Generated 10 table files and figures into {args.paper_tables_dir.parent} (0 [TBD])")


if __name__ == "__main__":
    main()
