# Speculative Decoding & Hybrid KV-Cache Compression

This repository investigates how **INT4 KV-cache quantization** and **sparse token eviction (Attention Sinks + Heavy-Hitters)** affect the token acceptance rate ($\alpha$) of **speculative decoding**, and whether an **entropy-adaptive lookahead policy** can recover decode speed without hurting output quality.

## Method

1. **Exact Modified Rejection Sampling** (`src/speculative/rejection_sampling.py`):
   Given draft distribution $q_i$ and target distribution $p_i$ for candidate token $x_i \sim q_i$, accept $x_i$ with probability $\min(1, p_i(x_i)/q_i(x_i))$. On rejection, sample from the normalized residual:
   $$p'_i(x) = \frac{\max(0, p_i(x) - q_i(x))}{\sum_{x'} \max(0, p_i(x') - q_i(x'))}$$
   Under greedy decoding ($T = 0$), this matches standard target autoregressive decoding token-for-token.

2. **Per-Channel Symmetric INT4 Quantization** (`src/kv_cache/quantized_cache.py`):
   Keys and values are quantized in sequence chunks using per-channel scales $s = \max |X| / 7$ and bit-packed into `uint8` (two 4-bit values per byte).

3. **Hybrid Sparse Eviction** (`src/kv_cache/sparse_eviction.py`):
   Retains the first $S=4$ Attention Sink tokens, top-$K$ Heavy-Hitter tokens (ranked via SnapKV observation-window pooling over the last 32 prompt queries), and the most recent $W=64$ window tokens within a proportional budget $\max(256, \lfloor 0.30 L \rfloor)$. In hybrid mode, Sinks, the recent window, and the top 15% Heavy-Hitters stay in FP16 while the remaining retained tokens are quantized to INT4.

4. **Adaptive Lookahead** (`src/speculative/adaptive_lookahead.py`):
   Adjusts draft length $k \in [k_{\min}, k_{\max}]$ using EMAs of draft entropy $H(q)$ and target-draft KL divergence $D_{\mathrm{KL}}(p \| q)$.

## Key Results (Qwen2.5-0.5B / 3B on NVIDIA T4 16GB)

### Latency, KV-Cache Footprint & Acceptance Rate

| Context | Baseline | TTFT (ms) | ITL (ms) | KV Cache (MB) | Compression | Acceptance ($\alpha$) |
|---:|---|---:|---:|---:|---:|---:|
| 512 | `baseline_ar` | 228.6 | 52.0 | 22.46 | 1.00x | 1.000 |
| 512 | `spec_fp16` | 515.4 | 34.6 | 22.46 | 1.00x | 1.000 |
| 512 | `spec_compressed_kv` | 1086.8 | 115.3 | 4.50 | 5.04x | 0.728 |
| 512 | `spec_adaptive_hybrid` | 1052.8 | 101.5 | 7.68 | 2.81x | 0.830 |
| 2048 | `baseline_ar` | 893.9 | 52.3 | 76.46 | 1.00x | 1.000 |
| 2048 | `spec_fp16` | 1319.1 | 36.4 | 76.46 | 1.00x | 0.956 |
| 2048 | `spec_compressed_kv` | 3747.4 | 135.4 | 7.29 | 10.89x | 0.534 |
| 2048 | `spec_adaptive_hybrid` | 3757.3 | 177.5 | 11.83 | 6.44x | 0.752 |
| 4096 | `baseline_ar` | 1873.3 | 75.5 | 148.46 | 1.00x | 1.000 |
| 4096 | `spec_fp16` | 2561.6 | 37.6 | 148.46 | 1.00x | 0.950 |
| 4096 | `spec_compressed_kv` | 8719.2 | 472.9 | 12.77 | 11.70x | 0.403 |
| 4096 | `spec_adaptive_hybrid` | 8591.5 | 251.5 | 18.93 | 7.77x | 0.294 |
| 8192 | `baseline_ar` | 4532.6 | 121.6 | 292.46 | 1.00x | 1.000 |
| 8192 | `spec_fp16` | 6196.7 | 43.7 | 292.46 | 1.00x | 0.968 |
| 8192 | `spec_compressed_kv` | 22212.2 | 580.5 | 23.45 | 12.45x | 0.232 |
| 8192 | `spec_adaptive_hybrid` | 21671.0 | 609.6 | 34.59 | 8.39x | 0.475 |

### WikiText-2 Perplexity (2048-Token Window)

| Baseline | Perplexity | Mean NLL | Compression Ratio |
|---|---:|---:|---:|
| `baseline_ar` | 1.300 | 0.262 | 1.00x |
| `spec_fp16` | 1.300 | 0.262 | 1.00x |
| `spec_adaptive_hybrid` | 1.437 | 0.362 | 1.72x |
| `spec_compressed_kv` | 1.500 | 0.405 | 1.86x |

### Needle-in-a-Haystack (2k, 8k, 16k)

- **Exact Retrieval vs. Eviction Decoupling:** `baseline_ar` and `spec_fp16` achieve **1.00** (100%) retrieval accuracy across 2048, 8192, and 16384 tokens. Under 30% target-side eviction (`spec_compressed_kv` at 12.2x–13.2x and `spec_adaptive_hybrid` at 7.3x–8.9x), speculative acceptance remains at $\alpha = 0.47\text{--}0.50$ for `spec_adaptive_hybrid` even at 16k, while passkey retrieval drops to 0.0 because target-side eviction drops low-attention needle spans prior to question-conditioned decoding.

### Plots

![Latency vs Context](results/colab_t4_qwen/plots/latency_vs_context.png)
![VRAM vs Context](results/colab_t4_qwen/plots/vram_vs_context.png)
![Acceptance vs Compression](results/colab_t4_qwen/plots/acceptance_vs_compression.png)

## Technical Report

The full IEEEtran LaTeX manuscript and BibTeX references are available in [paper/main.tex](paper/main.tex) and [paper/references.bib](paper/references.bib).

## Running Locally

```bash
pip install -r requirements.txt
pytest -v
python scripts/run_experiments.py --config configs/debug_cpu.yaml
```

## Running on Colab (T4 / L4)

Open `notebooks/colab_runner.ipynb` in Google Colab, or run:

```bash
python scripts/run_experiments.py --config configs/colab_t4_qwen.yaml
```
