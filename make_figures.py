"""
make_figures.py

Generate publication-quality figures from experiment results.
Outputs PNG files to figures/ directory.

Usage:
    python make_figures.py
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_DIR = Path("/workspace/data/translate_results")
FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

MODEL_SHORT = {
    "intfloat/e5-base-v2": "E5",
    "BAAI/bge-base-en-v1.5": "BGE",
    "Alibaba-NLP/gte-base-en-v1.5": "GTE",
    "nomic-ai/nomic-embed-text-v1.5": "Nomic",
    "Qwen/Qwen3-Embedding-0.6B": "Qwen-0.6B",
    "Qwen/Qwen3-Embedding-4B": "Qwen-4B",
}
MODEL_ORDER = ["E5", "BGE", "GTE", "Nomic", "Qwen-0.6B", "Qwen-4B"]

def short(name):
    return MODEL_SHORT.get(name, name)

def load_json(path):
    with open(path) as f:
        return json.load(f)


# ── Figure 1: Method comparison heatmap (Procrustes vs Ridge) ─────────────

def fig_heatmap():
    proc = load_json(RESULTS_DIR / "msmarco_procrustes/results.json")
    ridge = load_json(RESULTS_DIR / "msmarco_ridge/results.json")

    proc_map = {(short(r["source"]), short(r["target"])): r["ratio"] for r in proc}
    ridge_map = {(short(r["source"]), short(r["target"])): r["ratio"] for r in ridge}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, data, title in [
        (axes[0], proc_map, "Procrustes / Least-Squares"),
        (axes[1], ridge_map, "Ridge Regression"),
    ]:
        matrix = np.full((len(MODEL_ORDER), len(MODEL_ORDER)), np.nan)
        for i, src in enumerate(MODEL_ORDER):
            for j, tgt in enumerate(MODEL_ORDER):
                if i == j:
                    continue
                val = data.get((src, tgt), np.nan)
                matrix[i, j] = val

        im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1.05, aspect="equal")
        ax.set_xticks(range(len(MODEL_ORDER)))
        ax.set_xticklabels(MODEL_ORDER, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(MODEL_ORDER)))
        ax.set_yticklabels(MODEL_ORDER, fontsize=9)
        ax.set_xlabel("Target", fontsize=10)
        ax.set_ylabel("Source", fontsize=10)
        ax.set_title(title, fontsize=12, fontweight="bold")

        for i in range(len(MODEL_ORDER)):
            for j in range(len(MODEL_ORDER)):
                if i == j:
                    ax.text(j, i, "--", ha="center", va="center", fontsize=8, color="gray")
                    continue
                val = matrix[i, j]
                if np.isnan(val):
                    continue
                color = "white" if val < 0.5 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)

    fig.subplots_adjust(right=0.88)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Recall@10 Ratio (translated / native)", fontsize=10)

    fig.suptitle("Embedding Translation Quality: 6 Models × 30 Pairs on MS MARCO (1M docs)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 0.88, 0.96])
    out = FIGURES_DIR / "heatmap_procrustes_vs_ridge.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 2: Few-shot curve ─────────────────────────────────────────────

def fig_fewshot():
    data = load_json(RESULTS_DIR / "fewshot_curve/results.json")

    pair_labels = {
        ("BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2"): "BGE → E5 (768→768)",
        ("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5"): "E5 → GTE (768→768, prefix mismatch)",
        ("Alibaba-NLP/gte-base-en-v1.5", "Qwen/Qwen3-Embedding-0.6B"): "GTE → Qwen-0.6B (768→1024)",
        ("Qwen/Qwen3-Embedding-4B", "intfloat/e5-base-v2"): "Qwen-4B → E5 (2560→768)",
        ("intfloat/e5-base-v2", "Qwen/Qwen3-Embedding-4B"): "E5 → Qwen-4B (768→2560)",
        ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B"): "Qwen-4B → Qwen-0.6B (2560→1024)",
    }

    colors = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#009688"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, method, method_title in [
        (axes[0], "procrustes", "Procrustes / Least-Squares"),
        (axes[1], "ridge", "Ridge Regression"),
    ]:
        for idx, ((src, tgt), label) in enumerate(pair_labels.items()):
            subset = [r for r in data if r["source"] == src and r["target"] == tgt and r["method"] == method]
            if not subset:
                continue
            subset.sort(key=lambda r: r["train_size"])
            sizes = [r["train_size"] for r in subset]
            ratios = [r["ratio"] for r in subset]
            ax.plot(sizes, ratios, "o-", color=colors[idx], label=label, linewidth=1.5,
                    markersize=5, alpha=0.85)

        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5, linewidth=1)
        ax.text(55, 0.955, "95% native", fontsize=8, color="gray", alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("Training Examples (paired documents)", fontsize=10)
        ax.set_title(method_title, fontsize=12, fontweight="bold")
        ax.set_xlim(35, 7000)
        ax.set_ylim(-0.02, 1.08)
        ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
        ax.set_xticks([50, 100, 250, 500, 1000, 2500, 5000])
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Recall@10 Ratio", fontsize=10)
    axes[0].legend(fontsize=7.5, loc="lower left", framealpha=0.9)

    fig.suptitle("Few-Shot Translation: How Many Paired Examples Do You Need?",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fewshot_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 3: Cross-domain generalization (BEIR) ─────────────────────────

def fig_cross_domain():
    beir_datasets = {
        "SciFact": {
            "proc": RESULTS_DIR / "beir_scifact_procrustes/results.json",
            "ridge": RESULTS_DIR / "beir_scifact/results.json",
        },
        "FiQA": {
            "proc": RESULTS_DIR / "beir_fiqa_procrustes/results.json",
            "ridge": RESULTS_DIR / "beir_fiqa/results.json",
        },
        "NFCorpus": {
            "proc": RESULTS_DIR / "beir_nfcorpus_procrustes/results.json",
            "ridge": RESULTS_DIR / "beir_nfcorpus/results.json",
        },
    }

    msmarco_proc = load_json(RESULTS_DIR / "msmarco_procrustes/results.json")
    msmarco_ridge = load_json(RESULTS_DIR / "msmarco_ridge/results.json")

    highlight_pairs = [
        ("BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2", "BGE→E5"),
        ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B", "Qwen-4B→0.6B"),
        ("Qwen/Qwen3-Embedding-4B", "intfloat/e5-base-v2", "Qwen-4B→E5"),
        ("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5", "E5→GTE"),
    ]

    domain_names = ["MS MARCO", "SciFact", "FiQA", "NFCorpus"]
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    for ax, method_key, msmarco_data, title in [
        (axes[0], "proc", msmarco_proc, "Procrustes / Least-Squares"),
        (axes[1], "ridge", msmarco_ridge, "Ridge Regression"),
    ]:
        msmarco_map = {(r["source"], r["target"]): r["ratio"] for r in msmarco_data}

        x = np.arange(len(highlight_pairs))
        width = 0.19

        for d_idx, domain in enumerate(domain_names):
            ratios = []
            for src, tgt, label in highlight_pairs:
                if domain == "MS MARCO":
                    val = msmarco_map.get((src, tgt), 0)
                else:
                    beir_data = load_json(beir_datasets[domain][method_key])
                    beir_map = {(r["source"], r["target"]): r["ratio"] for r in beir_data}
                    val = beir_map.get((src, tgt), 0)
                ratios.append(val)

            offset = (d_idx - 1.5) * width
            bars = ax.bar(x + offset, ratios, width * 0.9, label=domain, color=colors[d_idx], alpha=0.85)

            for bar, val in zip(bars, ratios):
                if val > 0.01:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f"{val:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels([p[2] for p in highlight_pairs], fontsize=9)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 1.15)
        ax.axhline(y=0.95, color="gray", linestyle="--", alpha=0.4)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("Recall@10 Ratio", fontsize=10)
    axes[0].legend(fontsize=8, loc="upper right")

    fig.suptitle("Cross-Domain Generalization: MS MARCO Translators on BEIR Datasets",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "cross_domain_beir.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ── Figure 4: Method comparison bar chart (all methods on same pairs) ────

def fig_method_comparison():
    proc = load_json(RESULTS_DIR / "msmarco_procrustes/results.json")
    ridge = load_json(RESULTS_DIR / "msmarco_ridge/results.json")
    relrepr = load_json(RESULTS_DIR / "relative_repr/results.json")

    proc_map = {(r["source"], r["target"]): r["ratio"] for r in proc}
    ridge_map = {(r["source"], r["target"]): r["ratio"] for r in ridge}
    rr_map = {(r["source"], r["target"]): r["ratio_cross_model"]
              for r in relrepr if r["n_anchors"] == 1000}

    pairs = [
        ("BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2", "BGE→E5\n(768→768)"),
        ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B", "Qwen-4B→0.6B\n(2560→1024)"),
        ("Qwen/Qwen3-Embedding-4B", "intfloat/e5-base-v2", "Qwen-4B→E5\n(2560→768)"),
        ("Alibaba-NLP/gte-base-en-v1.5", "Qwen/Qwen3-Embedding-0.6B", "GTE→Qwen-0.6B\n(768→1024)"),
        ("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5", "E5→GTE\n(prefix mismatch)"),
        ("intfloat/e5-base-v2", "Qwen/Qwen3-Embedding-4B", "E5→Qwen-4B\n(768→2560)"),
    ]

    methods = ["Procrustes/LS", "Ridge", "Relative Repr\n(1000 anchors)"]
    method_colors = ["#2196F3", "#FF9800", "#9E9E9E"]

    x = np.arange(len(pairs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5.5))

    for m_idx, (method_name, data_map, color) in enumerate([
        ("Procrustes/LS", proc_map, method_colors[0]),
        ("Ridge", ridge_map, method_colors[1]),
        ("Relative Repr (1000 anchors)", rr_map, method_colors[2]),
    ]):
        ratios = []
        for src, tgt, label in pairs:
            ratios.append(data_map.get((src, tgt), 0))

        offset = (m_idx - 1) * width
        bars = ax.bar(x + offset, ratios, width * 0.85, label=method_name, color=color, alpha=0.85)

        for bar, val in zip(bars, ratios):
            if val > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, 0.02,
                        "0.00", ha="center", va="bottom", fontsize=7, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels([p[2] for p in pairs], fontsize=8.5)
    ax.set_ylabel("Recall@10 Ratio", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.3)
    ax.axhline(y=0.95, color="green", linestyle="--", alpha=0.3)
    ax.text(len(pairs) - 0.5, 0.955, "95% native", fontsize=8, color="green", alpha=0.6)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    ax.set_title("Method Comparison: Procrustes vs Ridge vs Relative Representations",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "method_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    fig_heatmap()
    fig_fewshot()
    fig_cross_domain()
    fig_method_comparison()
    print(f"\nAll figures saved to {FIGURES_DIR}/")
