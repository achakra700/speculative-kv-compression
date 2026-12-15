# Speculative Decoding & Hybrid KV-Cache Compression for Long-Context LLM Inference

A reproducible PyTorch research codebase investigating how **per-channel symmetric INT4 KV-cache quantization** and **sparse token eviction (Attention Sinks + Heavy-Hitter Oracle)** affect the token acceptance rate ($\alpha$) of exact **speculative decoding**, and how an **entropy- and KL-adaptive lookahead policy** recovers decode speedup without degrading output quality.

---

## Architecture Overview

```
                    +-------------------------------------------+
                    |   AdaptiveLookaheadController (k_t)       |
                    |   driven by H(q_draft) & D_KL(p || q)     |
                    +---------------------+---------------------+
                                          | k_t
                                          v
Prompt --> [Draft Model + INT4 QuantizedKVCache] --> k_t candidate tokens (q_1..q_k)
                                          |
                                          v
           [Target Model + SparseEvictionCache] --> parallel verification (p_1..p_{k+1})
             |-- Attention Sinks (first 4 tokens)  [FP16]
             |-- Top-K Heavy Hitters (cum. attn)   [FP16 in Hybrid / INT4 in Uniform]
             +-- Local Sliding Window (recent W)   [INT4 packed uint8]
                                          |
                                          v
           [Exact Modified Rejection Sampling] --> rollback rejected KV tail -> commit & evict
```

### Repository Layout

- `configs/`
  - `debug_cpu.yaml` — Fast CPU / tiny-model verification config (`gpt2`).
  - `colab_t4_qwen.yaml` — Production GPU benchmark config (`Qwen/Qwen2.5-0.5B` draft + `Qwen/Qwen2.5-7B` target in `fp16`).
- `src/speculative/`
  - `rejection_sampling.py` — Pure PyTorch exact modified rejection sampling with explicit draft/target KV-cache rollback and chunked prefill.
  - `adaptive_lookahead.py` — Online EMA controller adjusting lookahead length $k$ from draft Shannon entropy and target-draft KL divergence.
- `src/kv_cache/`
  - `quantized_cache.py` — Per-channel symmetric INT4 KV-cache with bit-packed `uint8` storage compatible with HuggingFace `Cache` / `DynamicCache`.
  - `sparse_eviction.py` — Hybrid Attention-Sink + Heavy-Hitter Oracle + Local Sliding Window cache with deferred post-verification eviction.
- `src/benchmarks/`
  - `profiler.py` — Measures TTFT, ITL, TPS, Peak CUDA VRAM, KV-cache footprint, compression ratio, acceptance rate ($\alpha$), and $D_{\mathrm{KL}}$.
  - `eval_perplexity.py` — Evaluates WikiText-2 perplexity and synthetic Needle-in-a-Haystack (2k, 8k, 16k contexts) retrieval accuracy.
  - `plot_results.py` — Generates publication-ready Matplotlib figures (`latency_vs_context.png`, `vram_vs_context.png`, `acceptance_vs_compression.png`).
- `scripts/run_experiments.py` — Unified CLI running all 4 baselines: `baseline_ar`, `spec_fp16`, `spec_compressed_kv`, `spec_adaptive_hybrid`.
- `tests/` — Pytest suite verifying exact greedy equivalence, unbiased stochastic sampling, INT4 packing/error bounds, eviction budgets, and rollback.
- `notebooks/colab_runner.ipynb` — Turnkey Google Colab T4/L4 execution notebook.

---

## Mathematical Formulation

### 1. Exact Modified Rejection Sampling
Given draft distribution $q_i(x)$ and target distribution $p_i(x)$ at step $i \in \{1, \dots, k\}$ for candidate token $x_i \sim q_i$:
- Accept $x_i$ with probability:
  $$\alpha_i = \min\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right)$$
- Upon first rejection at index $i$, resample $x_{\text{new}}$ from the normalized positive residual:
  $$p'_i(x) = \frac{\max(0, p_i(x) - q_i(x))}{\sum_{x'} \max(0, p_i(x') - q_i(x'))}$$
  yielding exact marginal distribution $P(\text{emit } x) = p_i(x)$. If all $k$ tokens are accepted, sample a bonus token from $p_{k+1}$. Under greedy decoding ($T = 0$), this guarantees token-for-token equivalence with standard target autoregressive decoding.

### 2. Per-Channel Symmetric INT4 Quantization
For each sequence chunk $X \in \mathbb{R}^{B \times H \times G \times D}$:
$$s = \frac{\max_{g} |X_{\dots, g, \dots}|}{7}, \quad X_q = \mathrm{clamp}\left(\mathrm{round}\left(\frac{X}{s}\right), -7, 7\right), \quad \hat{X} = X_q \cdot s$$
Two shifted 4-bit integers are packed per `uint8` byte along `head_dim`.

### 3. Hybrid Sparse Eviction (Attention Sinks + Heavy Hitters)
Cumulative attention importance per token position $t$ decays exponentially across verification commits:
$$\text{score}_t \leftarrow \gamma_{\text{decay}} \cdot \text{score}_t + \frac{1}{B H_q} \sum_{b,h,q} A_{b,h,q,t}$$
Active cache capacity is strictly bounded by $B = S_{\text{sink}} + K_{\text{HH}} + W_{\text{window}}$, keeping Sinks ($S=4$) and Heavy Hitters ($K_{\text{HH}}$) in FP16 and quantizing the Local Sliding Window ($W_{\text{window}}$) to INT4.

### 4. Entropy & KL-Adaptive Lookahead Controller
Using EMAs $\bar{H}_t$, $\bar{D}_t = \mathrm{EMA}(D_{\mathrm{KL}}(p \| q))$, and $\bar{\alpha}_t$:
$$s_H = \mathrm{clip}\left(\frac{H_{\text{high}} - \bar{H}_t}{H_{\text{high}} - H_{\text{low}}}, 0, 1\right), \quad s_{\text{KL}} = \exp\left(-\frac{\bar{D}_t}{\tau_{\text{KL}}}\right)$$
$$k_{\text{next}} = \mathrm{round}\Big(k_{\min} + (k_{\max} - k_{\min}) \cdot \big(0.7 \, s_H s_{\text{KL}} + 0.3 \, \bar{\alpha}_t\big)\Big)$$

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
pytest -v
```

### 3. Local CPU / Debug Dry Run (`gpt2`)
```bash
python scripts/run_experiments.py --config configs/debug_cpu.yaml
```
Outputs are written to `results/debug_cpu/` (`metrics.json`, `summary.csv`, `perplexity.json`, `niah.json`, and `plots/*.png`).

### 4. Production GPU Benchmarks (`Qwen2.5-0.5B` + `Qwen2.5-7B` on T4 / L4)
```bash
python scripts/run_experiments.py --config configs/colab_t4_qwen.yaml
```
Or open `notebooks/colab_runner.ipynb` directly in Google Colab.
