# Speculative Decoding with Hybrid KV-Cache Compression

Code and benchmark results for my project on combining speculative decoding with INT4 KV-cache quantization and sparse token eviction (`Qwen2.5-0.5B` draft + `Qwen2.5-3B` target on a 16GB T4).

- Paper: [paper/main.pdf](paper/main.pdf) ([LaTeX](paper/main.tex))
- Raw logs & tables: [results/](results/)

## What's in here

The goal was to see what happens to speculative decoding acceptance rate ($\alpha$) when the target model's KV-cache is compressed, and whether keeping heavy-hitters in FP16 + adapting the lookahead length $k$ helps recover speed.

Main takeaways from the T4 runs (`results/colab_t4_qwen/`):
- At 8,192 tokens, `spec_adaptive_hybrid` cuts KV-cache size by **8.39x** (292.46 MB to 34.59 MB) and keeps total peak VRAM slightly lower than single-model `baseline_ar` (7447 MB vs. 7504 MB).
- Keeping the top 15% heavy-hitters in FP16 and adapting $k$ raises $\alpha$ at 8k from `0.223` (`spec_compressed_kv`) to `0.480`, and lowers WikiText-2 perplexity from `1.500` to `1.437` (baseline is `1.300`).
- On 16k Needle-in-a-Haystack, `baseline_ar` and `spec_fp16` both get `1.00` accuracy, while target-side eviction drops passkey retrieval to `0.00` even though $\alpha$ stays around `0.50`—the target model forgets the needle and falls back to generic text that the draft model also agrees with.

![Latency vs Context](results/colab_t4_qwen/plots/latency_vs_context.png)
![VRAM vs Context](results/colab_t4_qwen/plots/vram_vs_context.png)
![Acceptance vs Compression](results/colab_t4_qwen/plots/acceptance_vs_compression.png)

## Layout

- `configs/` — `debug_cpu.yaml` (`gpt2` on CPU) and `colab_t4_qwen.yaml` (`Qwen2.5-0.5B` / `3B` on T4)
- `src/speculative/` — `rejection_sampling.py` (exact modified rejection sampling from scratch) and `adaptive_lookahead.py`
- `src/kv_cache/` — `quantized_cache.py` (packed INT4) and `sparse_eviction.py` (sinks + SnapKV observation window + local window)
- `src/benchmarks/` — `profiler.py`, `eval_perplexity.py`, `plot_results.py`
- `scripts/run_experiments.py` — CLI entry point for all 4 baselines
- `tests/` — unit tests for greedy equivalence, quantization/eviction, and lookahead
- `notebooks/colab_runner.ipynb` — Colab notebook for T4/L4 runs
- `paper/` — IEEEtran source and compiled PDF
- `results/` — JSON logs, CSV tables (`results/tables/`), and plots

## Setup & Running

```bash
pip install -r requirements.txt
pytest -v
python scripts/run_experiments.py --config configs/debug_cpu.yaml
```

For the Qwen2.5 T4 benchmark:

```bash
python scripts/run_experiments.py --config configs/colab_t4_qwen.yaml
```
