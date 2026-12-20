# Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling

<p align="center">
  <a href="https://arxiv.org/abs/2612.20844"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="arXiv"></a>
  <a href="https://papers.guo-ping.com/delta-softmax/"><img src="https://img.shields.io/badge/Project-Interactive_Page-1C549B" alt="Interactive Project Page"></a>
  <a href="https://huggingface.co/pgg3/Qwen3.5-9B-DeltaSoftmax"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen3.5--9B--DeltaSoftmax-ffc107" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/Kernels-CUDA%20Triton%20%7C%20Apple%20Metal-0E8A72" alt="CUDA Triton & Apple Metal">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="Delta-Softmax Overview and 8x Super-Rank Overwriting">
</p>

**Delta-Softmax Attention** makes full attention key-selectively erasable, decoupling active KV memory from sequence length while preserving recall beyond head rank:

- **Key-Selective Erasure**: Thresholded cosine kernel (κ > 0) gives exponential interference-free erasure with exact zero decay on persistent facts.
- **Constant-Memory Scaling**: Page-aligned erasure (B = 16) and Survival-Time RoPE turn soft training decay into 0.0 B/tok physical page removal.
- **Zero-LoRA & RLSE**: Adapts frozen Qwen3.5-9B with 0.38% parameters (130 MB) across any fixed pool: beats full KV on LongBench v2 in a 2,048 MB pool (54.87% vs. 53.28%; 2,097 MB / 3.9× smaller 262K state) and shrinks 262K state 12.0× (8,241 → 689 MB) in a 640 MB pool (46.92% vs. 38.77% StreamingLLM).

---

## Key Results

### 1. Frozen-Backbone Retrofit: Qwen3.5-9B-DeltaSoftmax (+0.38% Parameters)

<p align="center">
  <img src="assets/fig3_qwen35_9b_262k.png" width="98%" alt="Qwen3.5-9B-DeltaSoftmax 4K-262K Constant-Memory Scaling">
</p>

| Model | Pool Cap | LongBench&nbsp;v2 | Peak&nbsp;KV&nbsp;(MB) | EvalScope | 262K&nbsp;State |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5&#8209;9B&nbsp;(Full&nbsp;Memory) | Unbounded | 53.28% | 2,918/5,024 | 77.60% | 8,241&nbsp;MB |
| Qwen3.5&#8209;9B&nbsp;(StreamingLLM) | 640&nbsp;MB | 38.77% | 638/640 | — | — |
| **Qwen3.5&#8209;9B&#8209;DeltaSoftmax** | Unlimited | **55.47%** | 3,003/5,183 | **80.13%** | 5,292&nbsp;MB&nbsp;(−43.8%) |
| **Qwen3.5&#8209;9B&#8209;DeltaSoftmax** | 2048&nbsp;MB | 54.87% | 1,745/2,048 | 78.86% | 2,097&nbsp;MB&nbsp;(3.9×,&nbsp;0.0&nbsp;B/tok) |
| **Qwen3.5&#8209;9B&#8209;DeltaSoftmax** | 640&nbsp;MB | 46.92% | 638/640 | — | **689&nbsp;MB**&nbsp;(12.0×,&nbsp;0.0&nbsp;B/tok) |

> BF16 evaluation via EvalScope 1.15.1 (5-task reasoning/instruction suite and LongBench v2 503 Qs with 32K Thinking CoT). On full 500-prompt 128K NVIDIA RULER (`lm-eval` 0.4.13, 6,500 prompts), 640 MB reaches 68.34% vs. 28.25% for StreamingLLM (2048 MB reaches 78.99% vs. 94.00% full memory).

### 2. Matched-Backbone Pretraining (345M, 7.52B Tokens on FineWeb-Edu 4K)

| Method | Params | FineWeb&nbsp;↓ | 4K&nbsp;KV&nbsp;↓ | WikiText&nbsp;↓ | 8&#8209;Task&nbsp;↑ | PG19&nbsp;16K&nbsp;↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformer++ | 336.1M | 13.05 | 100.0% | 31.54 | 44.7% | 46.62 |
| Gated&nbsp;DeltaNet | 424.8M | 12.53 | Linear | 29.49 | **45.6%** | **19.85** |
| Gated&nbsp;DeltaNet&#8209;H&nbsp;(3:1) | 402.6M | 12.50 | 25.0% | 29.44 | 44.5% | 21.17 |
| **Delta&#8209;Softmax** | 348.9M | 13.16/13.16 | 49.2% | 31.20/31.19 | 44.7/44.7% | 27.22/23.74 |
| **Delta&#8209;Softmax&#8209;H&nbsp;(3:1)** | 405.8M | **12.45/12.45** | **11.9%** | **29.20/29.13** | **45.6/45.6%** | 22.70/22.62 |

> Ours reports Soft Read / Hard Evict (ε = 0.01) from a single checkpoint. PG19 evaluates the full 100-book test split; on 4K RULER diverse essays (500 prompts), Delta-Softmax-H reaches 62.0% vs. 38.8% for Gated DeltaNet-H (3:1) and 11.2% for Gated DeltaNet.

---

## Core Spherical-Cap Erasure Kernel in ~25 Lines of PyTorch

```python
import torch
import torch.nn.functional as F

def delta_softmax_page_log_mass(
    u: torch.Tensor,      # [B, H_kv, T, D_e] L2-normalized erase queries
    w_tok: torch.Tensor,  # [B, H_kv, T, D_e] salience-weighted erase keys
    beta: torch.Tensor,   # [B, H_kv, T]      non-negative erase rates
    gamma: torch.Tensor,  # [B, H_kv, T]      rectified write gates in [0, 1)
    kappa: torch.Tensor,  # [H_kv]            per-head cosine thresholds in (0, 1)
    block_size: int = 16,
) -> torch.Tensor:
    bsz, h_kv, seq_len, d_e = u.shape
    n_pages = seq_len // block_size
    used = n_pages * block_size

    # 1. Page-aligned spherical summary w_p and mean write susceptibility gamma_p
    w_pages = F.normalize(w_tok[:, :, :used].view(bsz, h_kv, n_pages, block_size, d_e).sum(3), dim=-1)
    g_pages = gamma[:, :, :used].view(bsz, h_kv, n_pages, block_size).mean(3)

    # 2. Thresholded spherical-cap overlap: zero damage outside the cap (cos <= kappa_h)
    sim = torch.matmul(w_pages, u.transpose(-1, -2))  # [B, H_kv, P, T]
    kap = kappa.view(1, h_kv, 1, 1)
    hinge = (F.relu(sim - kap) / (1.0 - kap).clamp_min(1e-4)).square()

    # 3. Causal cumulative log-survival bias l_{h,p}(t) <= 0; physically evict page p once exp(l) < eps
    p_idx = torch.arange(n_pages, device=u.device).view(1, 1, n_pages, 1)
    t_idx = torch.arange(seq_len, device=u.device).view(1, 1, 1, seq_len)
    damage = torch.where(t_idx > ((p_idx + 1) * block_size - 1), g_pages.unsqueeze(-1) * beta.unsqueeze(2) * hinge, 0.0)
    return -torch.cumsum(damage, dim=-1)
```

---

## Quickstart

### 1. Installation & Instant Local Verification (< 15 Seconds on CPU / Mac / GPU)

```bash
git clone https://github.com/pgg3/delta-softmax.git
cd delta-softmax
pip install -e ".[dev]"

# Verify operator invariants, 0.0 B/tok block-pool streaming, and all paper JSON artifacts
pytest -q
python scripts/demo_qwen35_9b_deltasoftmax.py --mode smoke --device cpu

# Regenerate all empirical LaTeX tables and result figures from results/*.json
python scripts/build_paper_assets.py
```

### 2. Inference with Qwen3.5-9B-DeltaSoftmax

Keeps [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) 100% frozen and attaches the 130 MB (33.96M params) erasure module from [`pgg3/Qwen3.5-9B-DeltaSoftmax`](https://huggingface.co/pgg3/Qwen3.5-9B-DeltaSoftmax):

```python
import torch
from transformers import AutoTokenizer
from delta_softmax import Qwen35DeltaSoftmaxForCausalLM

device = "cuda"
model = Qwen35DeltaSoftmaxForCausalLM.from_pretrained(
    "pgg3/Qwen3.5-9B-DeltaSoftmax",
    base_model_name_or_path="Qwen/Qwen3.5-9B",
    pool_mb=2048.0,          # Fixed 0.0 B/tok physical KV pool (try 2048.0, 640.0, or 0.0 for Unlimited)
    kv_dtype="bf16",
    quant_mode="none",       # Optional low-VRAM weight quantization: "none" | "int8" | "fp8" | "int4"
    device=device,
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")

prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Derive why fixed-size linear recurrences hit a strict rank ceiling."}],
    tokenize=False,
    add_generation_prompt=True,
)
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
output_ids, telemetry = model.prefill_and_generate_stream(
    input_ids, max_new_tokens=512, eos_token_ids=(tokenizer.eos_token_id,)
)
print(tokenizer.decode(output_ids[0], skip_special_tokens=False))
print("Memory telemetry:", telemetry)
```

### 3. Apple Silicon (Mac M1–M4) Metal & MLX Runtime

Includes zero-build Metal kernels (`delta_softmax/qwen35/kernels_metal.py`) plus ready-to-run MLX 4-bit ([`pgg3/Qwen3.5-9B-DeltaSoftmax-MLX-4bit`](https://huggingface.co/pgg3/Qwen3.5-9B-DeltaSoftmax-MLX-4bit)) and 8-bit ([`pgg3/Qwen3.5-9B-DeltaSoftmax-MLX-8bit`](https://huggingface.co/pgg3/Qwen3.5-9B-DeltaSoftmax-MLX-8bit)) packages for 0.0 B/tok inference on 16 GB+ Macs:

```bash
# Instant Apple Metal JIT smoke check on Mac
python scripts/demo_qwen35_9b_deltasoftmax.py --mode smoke --device mps --quant-mode int8

# Run Qwen3.5-9B-DeltaSoftmax on Apple Silicon (~9.6 GB INT8 weights + fixed 640 MB KV pool)
python scripts/demo_qwen35_9b_deltasoftmax.py \
  --mode generate \
  --erasure-model pgg3/Qwen3.5-9B-DeltaSoftmax \
  --base-model Qwen/Qwen3.5-9B \
  --device mps \
  --quant-mode int8 \
  --pool-mb 640
```

### 4. Reproducing the 4K → 262K Scaling Curve

```bash
python scripts/demo_qwen35_9b_deltasoftmax.py \
  --mode profile-262k \
  --erasure-model pgg3/Qwen3.5-9B-DeltaSoftmax \
  --base-model Qwen/Qwen3.5-9B \
  --pool-mb 640 \
  --device cuda
```

---

## Repository Structure

```text
delta-softmax/
├── configs/
│   ├── qwen35_9b_deltasoftmax.json   # Official Qwen3.5-9B-DeltaSoftmax runtime config
│   └── qwen35_tiny_smoke.json        # Fast CPU/GPU smoke-test config
├── delta_softmax/
│   ├── operator.py                   # Reference PyTorch Delta-Softmax & Survival-Time RoPE layer
│   └── qwen35/                       # High-throughput paged Triton/Metal/PyTorch 9B runtime
├── results/
│   ├── exp1_synthetic/               # MQAR-Overwrite (K=32/128/256, 8x) & Scoped Scratchpad JSONs
│   ├── exp2_granularity_125m/        # Matched-backbone 125M granularity & hybrid ablation JSONs
│   ├── exp2b_matched_345m/           # Matched-backbone 345M (7.52B tokens) pretraining & RULER JSONs
│   └── exp3_retrofit_9b/             # Qwen3.5-9B-DeltaSoftmax 262K curves, EvalScope, LongBench v2 & RULER
├── scripts/
│   ├── demo_qwen35_9b_deltasoftmax.py
│   └── build_paper_assets.py         # Deterministic generator for empirical paper tables and result figures
└── tests/                            # Operator, runtime, and artifact-integrity test suite
```

---

## Citation

```bibtex
@article{guo2026deltasoftmax,
  title   = {Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling},
  author  = {Guo, Ping and Zhang, Tiantian and Zhang, Rui and Song, Xiaotian and Lin, Xi and Yuan, Mingxuan},
  journal = {arXiv preprint arXiv:2612.20844},
  year    = {2026}
}
```

## License

Released under the [Apache-2.0 License](LICENSE).
