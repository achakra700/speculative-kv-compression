"""Publication-ready Matplotlib visualizations for speculative decoding & KV-cache experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


BASELINE_LABELS: Dict[str, str] = {
    "baseline_ar": "Baseline AR (FP16)",
    "spec_fp16": "Speculative (FP16 KV)",
    "spec_compressed_kv": "Speculative + INT4/Sparse KV",
    "spec_adaptive_hybrid": "Speculative + Hybrid HH/INT4 + Adaptive k",
}

BASELINE_COLORS: Dict[str, str] = {
    "baseline_ar": "#4C72B0",
    "spec_fp16": "#55A868",
    "spec_compressed_kv": "#DD8452",
    "spec_adaptive_hybrid": "#C44E52",
}

BASELINE_MARKERS: Dict[str, str] = {
    "baseline_ar": "o",
    "spec_fp16": "s",
    "spec_compressed_kv": "^",
    "spec_adaptive_hybrid": "D",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_latency_vs_context(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Inter-Token Latency (ms) and Throughput (TPS) vs. Context Length."""
    _configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    for baseline, grp in df.groupby("baseline"):
        grp = grp.sort_values("context_length")
        label = BASELINE_LABELS.get(baseline, baseline)
        color = BASELINE_COLORS.get(baseline, None)
        marker = BASELINE_MARKERS.get(baseline, "o")

        axes[0].plot(
            grp["context_length"],
            grp["itl_ms"],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
        )
        axes[1].plot(
            grp["context_length"],
            grp["tokens_per_sec"],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
        )

    axes[0].set_title("Inter-Token Latency vs. Context Length")
    axes[0].set_xlabel("Context Length (tokens)")
    axes[0].set_ylabel("Mean ITL (ms / token)")

    axes[1].set_title("Decode Throughput vs. Context Length")
    axes[1].set_xlabel("Context Length (tokens)")
    axes[1].set_ylabel("Tokens / Sec (TPS)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=2, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_vram_vs_context(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot KV-Cache Footprint and Peak CUDA VRAM vs. Context Length."""
    _configure_style()
    use_vram = bool((df["peak_vram_mb"] > 0.0).any())
    fig, axes = plt.subplots(1, 2 if use_vram else 1, figsize=(12 if use_vram else 6.5, 4.6))
    ax_list = list(axes) if use_vram else [axes]

    for baseline, grp in df.groupby("baseline"):
        grp = grp.sort_values("context_length")
        label = BASELINE_LABELS.get(baseline, baseline)
        color = BASELINE_COLORS.get(baseline, None)
        marker = BASELINE_MARKERS.get(baseline, "o")

        ax_list[0].plot(
            grp["context_length"],
            grp["kv_cache_mb"],
            label=label,
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
        )
        if use_vram:
            ax_list[1].plot(
                grp["context_length"],
                grp["peak_vram_mb"],
                label=label,
                color=color,
                marker=marker,
                linewidth=2.0,
                markersize=6,
            )

    ax_list[0].set_title("KV-Cache Footprint vs. Context Length")
    ax_list[0].set_xlabel("Context Length (tokens)")
    ax_list[0].set_ylabel("Active KV-Cache Size (MB)")
    ax_list[0].legend(fontsize=8)

    if use_vram:
        ax_list[1].set_title("Peak CUDA VRAM vs. Context Length")
        ax_list[1].set_xlabel("Context Length (tokens)")
        ax_list[1].set_ylabel("Peak Allocated VRAM (MB)")
        ax_list[1].legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_acceptance_vs_compression(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Speculative Acceptance Rate (alpha) & KL-Divergence vs. KV Compression Ratio."""
    _configure_style()
    spec_df = df[df["baseline"] != "baseline_ar"].copy()
    if spec_df.empty:
        spec_df = df.copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    for baseline, grp in spec_df.groupby("baseline"):
        label = BASELINE_LABELS.get(baseline, baseline)
        color = BASELINE_COLORS.get(baseline, None)
        marker = BASELINE_MARKERS.get(baseline, "o")
        grp = grp.sort_values("compression_ratio")

        axes[0].scatter(
            grp["compression_ratio"],
            grp["acceptance_rate"],
            label=label,
            color=color,
            marker=marker,
            s=75,
            alpha=0.9,
        )
        axes[0].plot(grp["compression_ratio"], grp["acceptance_rate"], color=color, alpha=0.45, linewidth=1.2)

        axes[1].scatter(
            grp["compression_ratio"],
            grp["mean_kl_divergence"],
            label=label,
            color=color,
            marker=marker,
            s=75,
            alpha=0.9,
        )
        axes[1].plot(
            grp["compression_ratio"], grp["mean_kl_divergence"], color=color, alpha=0.45, linewidth=1.2
        )

    axes[0].set_title("Acceptance Rate (alpha) vs. Compression Ratio")
    axes[0].set_xlabel("KV Compression Ratio (FP16 / Compressed)")
    axes[0].set_ylabel("Mean Acceptance Rate (alpha)")
    axes[0].set_ylim(0.0, 1.05)

    axes[1].set_title("Target-Draft KL Divergence vs. Compression Ratio")
    axes[1].set_xlabel("KV Compression Ratio (FP16 / Compressed)")
    axes[1].set_ylabel("Mean D_KL(p_target || q_draft)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=2, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(results_dir: Path) -> List[Path]:
    """Read ``summary.csv`` (or ``metrics.json``) from ``results_dir`` and write all plots."""
    csv_path = results_dir / "summary.csv"
    json_path = results_dir / "metrics.json"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    elif json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw).groupby(["baseline", "context_length"], as_index=False).mean(numeric_only=True)
    else:
        raise FileNotFoundError(f"Neither {csv_path} nor {json_path} found.")

    plots_dir = results_dir / "plots"
    generated = [
        plot_latency_vs_context(df, plots_dir / "latency_vs_context.png"),
        plot_vram_vs_context(df, plots_dir / "vram_vs_context.png"),
        plot_acceptance_vs_compression(df, plots_dir / "acceptance_vs_compression.png"),
    ]
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark plots from JSON/CSV experiment logs.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory with summary.csv / metrics.json.")
    args = parser.parse_args()
    paths = generate_all_plots(args.results_dir)
    for p in paths:
        print(f"Saved plot: {p}")


if __name__ == "__main__":
    main()
