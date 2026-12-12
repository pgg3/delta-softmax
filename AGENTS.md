# Repository Engineering Guidelines

1. **Verified Operator Scope**: `delta_softmax` implements the thresholded cosine spherical-cap erasure operator (`Delta-Softmax`), page-aligned physical KV state removal (`B = 16`), Survival-Time RoPE, and the `Qwen3.5-9B-DeltaSoftmax` shared physical block-pool runtime reported in the manuscript.
2. **Deterministic Paper Assets**: Every JSON under `results/` is schema-validated and free of machine-specific filesystem paths. All LaTeX tables and publication figures are generated deterministically via `python scripts/build_paper_assets.py`.
3. **Testing**: Run `pytest -q` before committing changes to `delta_softmax/`, `results/`, or `scripts/`.
