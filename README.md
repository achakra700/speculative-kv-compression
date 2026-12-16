# Speculative Decoding & Hybrid KV-Cache Compression

**Technical Report:** [paper/main.pdf](paper/main.pdf) ([LaTeX source](paper/main.tex)) | **Benchmark Results:** [results/](results/)

This repository investigates how **INT4 KV-cache quantization** and **sparse token eviction (Attention Sinks + Heavy-Hitters)** affect the token acceptance rate ($\alpha$) of **speculative decoding**, and whether an **entropy-adaptive lookahead policy** can recover decode speed without hurting output quality.

## Key Empirical Results (NVIDIA T4 16GB)

Evaluated on `Qwen/Qwen2.5-0.5B` (draft) and `Qwen/Qwen2.5-3B` (target) in `float16` across 512–16,384 tokens:

- **KV-Cache Compression (8,192 tokens):** `spec_adaptive_hybrid` reduces KV-cache memory by **8.39x** ($292.46\,\text{MB} \rightarrow 34.59\,\text{MB}$, an 88.2% reduction), lowering total peak GPU VRAM below `baseline_ar` ($7447.0\,\text{MB}$ vs. $7504.0\,\text{MB}$).
- **Acceptance-Rate Recovery:** Retaining the top 15% Heavy-Hitters in FP16 with entropy-adaptive lookahead recovers **2.16x** higher acceptance rate over static INT4-sparse compression at 8,192 tokens ($\alpha = 0.480$ vs. $0.223$).
- **WikiText-2 Perplexity:** `spec_adaptive_hybrid` (`1.4367`) cuts perplexity degradation by **31.5%** relative to `spec_compressed_kv` (`1.4996`), compared to `1.3000` for `baseline_ar` / `spec_fp16`.
- **Needle-in-a-Haystack (16k):** `baseline_ar` and `spec_fp16` achieve **1.00** retrieval accuracy up to 16,384 tokens, whereas target-side eviction exhibits *acceptance–retrieval decoupling* ($\alpha = 0.500$ at 16k despite `0.00` passkey retrieval).

![Latency vs Context](results/colab_t4_qwen/plots/latency_vs_context.png)
![VRAM vs Context](results/colab_t4_qwen/plots/vram_vs_context.png)
![Acceptance vs Compression](results/colab_t4_qwen/plots/acceptance_vs_compression.png)

## Method

1. **Exact Modified Rejection Sampling** (`src/speculative/rejection_sampling.py`):
   Accepts draft token $x_i \sim q_i$ with probability $\min(1, p_i(x_i)/q_i(x_i))$ and resamples from $\max(0, p_i - q_i)$ on rejection.
2. **Per-Channel Symmetric INT4 Quantization** (`src/kv_cache/quantized_cache.py`):
   Quantizes KV chunks with per-channel scales $s = \max |X| / 7$ and packs two 4-bit values per `uint8` byte.
3. **Hybrid Sparse Eviction** (`src/kv_cache/sparse_eviction.py`):
   Retains $S=4$ Attention Sinks, top-$K$ Heavy-Hitters (SnapKV observation-window pooling), and $W=64$ recent window tokens within $\max(256, \lfloor 0.30 L \rfloor)$.
4. **Adaptive Lookahead** (`src/speculative/adaptive_lookahead.py`):
   Dynamically adjusts lookahead $k \in [k_{\min}, k_{\max}]$ from draft entropy $H(q)$ and KL divergence $D_{\mathrm{KL}}(p \| q)$.

## Repository Structure

- `configs/` — `debug_cpu.yaml` (`gpt2` CPU) and `colab_t4_qwen.yaml` (`Qwen2.5-0.5B` / `3B` T4 GPU)
- `src/speculative/` — `rejection_sampling.py`, `adaptive_lookahead.py`
- `src/kv_cache/` — `quantized_cache.py`, `sparse_eviction.py`
- `src/benchmarks/` — `profiler.py`, `eval_perplexity.py`, `plot_results.py`
- `scripts/run_experiments.py` — Unified CLI for all 4 baselines
- `tests/` — Unit tests for greedy equivalence, INT4 quantization, eviction, and adaptive lookahead
- `notebooks/colab_runner.ipynb` — Google Colab T4/L4 execution notebook
- `paper/` — IEEEtran technical report (`main.tex`, `references.bib`, `main.pdf`)
- `results/` — Raw JSON logs, summary CSV tables (`results/tables/`), and plots

## Quickstart / Reproducibility

```bash
pip install -r requirements.txt
pytest -v
python scripts/run_experiments.py --config configs/debug_cpu.yaml
```

For full T4/L4 GPU benchmarks:

```bash
python scripts/run_experiments.py --config configs/colab_t4_qwen.yaml
```
