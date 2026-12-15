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
   Retains the first $S=4$ Attention Sink tokens, top-$K$ Heavy-Hitter tokens (ranked by exponentially decayed attention mass), and the most recent $W$ window tokens. In hybrid mode, Sinks and Heavy-Hitters stay in FP16 while the local window is quantized to INT4.

4. **Adaptive Lookahead** (`src/speculative/adaptive_lookahead.py`):
   Adjusts draft length $k \in [k_{\min}, k_{\max}]$ using EMAs of draft entropy $H(q)$ and target-draft KL divergence $D_{\mathrm{KL}}(p \| q)$.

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

## Results

Run `configs/colab_t4_qwen.yaml` to populate `results/colab_t4_qwen/` with `summary.csv`, `perplexity.json`, `niah.json`, and plots (`latency_vs_context.png`, `vram_vs_context.png`, `acceptance_vs_compression.png`).
