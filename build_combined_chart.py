"""Build the combined 2x2 heatmap (two corpora × two metrics).

Reads from results/ directory, writes to charts/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
CHARTS_DIR = REPO_ROOT / "charts"


def panel(ax, grid, k1_values, b_values, title):
    g = np.array(grid)
    im = ax.imshow(g, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(b_values)))
    ax.set_xticklabels([f"{b:.2f}" for b in b_values])
    ax.set_yticks(range(len(k1_values)))
    ax.set_yticklabels([f"{k:.1f}" for k in k1_values])
    ax.set_xlabel("b (length normalization)")
    ax.set_ylabel("k1 (TF saturation)")
    ax.set_title(title, fontsize=10)
    for i in range(len(k1_values)):
        for j in range(len(b_values)):
            ax.text(j, i, f"{g[i,j]:.3f}", ha="center", va="center",
                    color="white" if g[i,j] < g.mean() else "black", fontsize=7)
    plt.colorbar(im, ax=ax)
    if 1.2 in k1_values and 0.75 in b_values:
        ax.scatter([b_values.index(0.75)], [k1_values.index(1.2)],
                   marker="x", s=110, color="red", linewidths=2)


def main():
    CHARTS_DIR.mkdir(exist_ok=True)
    corpus_a = json.loads((RESULTS_DIR / "corpus_a_aggregated_results.json").read_text())
    wands = json.loads((RESULTS_DIR / "bm25_grid_wands_results.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    panel(axes[0, 0], corpus_a["mrr_grid"], corpus_a["k1_values"], corpus_a["b_values"],
          f"MRR — Corpus A: Spanish grocery (anonymous, {corpus_a['n_products']} products, "
          f"{corpus_a['n_queries']} queries, σ/μ={corpus_a['doc_length_std']/corpus_a['doc_length_mean']:.2f})")

    panel(axes[0, 1], corpus_a["ndcg_grid"], corpus_a["k1_values"], corpus_a["b_values"],
          "NDCG@10 — Corpus A: Spanish grocery (same corpus)")

    panel(axes[1, 0], wands["mrr_grid"], wands["k1_values"], wands["b_values"],
          f"MRR — Corpus B: WANDS public (Wayfair furniture, {wands['n_products']} products, "
          f"{wands['n_queries']} queries, σ/μ={wands['doc_length_std']/wands['doc_length_mean']:.2f})")

    panel(axes[1, 1], wands["ndcg_grid"], wands["k1_values"], wands["b_values"],
          "NDCG@10 — Corpus B: WANDS public (same corpus)")

    fig.suptitle(
        "BM25Okapi grid search across two short-text e-commerce catalogs\n"
        "Red ✗ = Lucene defaults (k1=1.2, b=0.75). Both corpora favour smaller k1 and smaller b.",
        fontsize=12, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = CHARTS_DIR / "bm25_grid_combined.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
