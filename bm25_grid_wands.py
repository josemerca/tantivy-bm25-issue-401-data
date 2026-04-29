"""BM25 k1/b grid search on the public WANDS e-commerce dataset.

Companion code for the comment posted on tantivy issue #401:
https://github.com/quickwit-oss/tantivy/issues/401

WANDS (Wayfair ANnotated Search dataset) is Wayfair's open-licensed
benchmark for e-commerce product search:
https://github.com/wayfair/WANDS

Run from the repo root after `./download_wands.sh`:

    python bm25_grid_wands.py

Outputs:
  results/bm25_grid_wands_results.json
  charts/bm25_k1_b_heatmap_wands.png
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from rank_bm25 import BM25Okapi

REPO_ROOT = Path(__file__).resolve().parent
WANDS_DIR = REPO_ROOT / "wands_data"
RESULTS_DIR = REPO_ROOT / "results"
CHARTS_DIR = REPO_ROOT / "charts"


def normalize_text(text: str) -> str:
    text = text.lower()
    nfkd = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in nfkd if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()


def mrr_score(ranked_ids: list[int], relevant: set[int]) -> float:
    for i, pid in enumerate(ranked_ids, 1):
        if pid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_ids: list[int], relevant: set[int], k: int = 10) -> float:
    dcg = 0.0
    for i, pid in enumerate(ranked_ids[:k]):
        if pid in relevant:
            dcg += 1.0 / math.log2(i + 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def main():
    if not (WANDS_DIR / "product.csv").exists():
        sys.exit(
            "WANDS data not found. Run `./download_wands.sh` first or download "
            "product.csv, query.csv, label.csv from "
            "https://github.com/wayfair/WANDS into ./wands_data/"
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    CHARTS_DIR.mkdir(exist_ok=True)

    print("Loading WANDS products (product_name only)...", flush=True)
    pid_to_name: dict[int, str] = {}
    with (WANDS_DIR / "product.csv").open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                pid = int(row["product_id"])
                name = row.get("product_name") or ""
                if name:
                    pid_to_name[pid] = name
            except (ValueError, KeyError):
                continue
    print(f"  {len(pid_to_name)} products", flush=True)

    print("Loading queries...", flush=True)
    qid_to_text: dict[int, str] = {}
    with (WANDS_DIR / "query.csv").open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                qid_to_text[int(row["query_id"])] = row["query"]
            except (ValueError, KeyError):
                continue
    print(f"  {len(qid_to_text)} queries", flush=True)

    print("Loading labels (Exact judgments only as relevant)...", flush=True)
    qid_to_relevant: dict[int, set[int]] = defaultdict(set)
    with (WANDS_DIR / "label.csv").open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                if row.get("label") == "Exact":
                    qid_to_relevant[int(row["query_id"])].add(int(row["product_id"]))
            except (ValueError, KeyError):
                continue
    eval_queries = [
        (qid, text) for qid, text in qid_to_text.items() if qid_to_relevant.get(qid)
    ]
    print(f"  {len(eval_queries)} queries with ≥1 Exact judgment", flush=True)

    print("Tokenizing corpus (product_name field, apples-to-apples short titles)...", flush=True)
    pids_sorted = sorted(pid_to_name.keys())
    corpus = [tokenize(pid_to_name[pid]) for pid in pids_sorted]
    lengths = [len(d) for d in corpus]
    mean_len = float(np.mean(lengths))
    std_len = float(np.std(lengths))
    print(f"  doc length: mean={mean_len:.2f}, std={std_len:.2f}, σ/μ={std_len/mean_len:.3f}", flush=True)

    K1_VALUES = [0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0]
    B_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]

    grid_mrr = np.zeros((len(K1_VALUES), len(B_VALUES)))
    grid_ndcg = np.zeros((len(K1_VALUES), len(B_VALUES)))

    for i, k1 in enumerate(K1_VALUES):
        for j, b in enumerate(B_VALUES):
            print(f"Eval k1={k1}, b={b}...", flush=True)
            bm25 = BM25Okapi(corpus, k1=k1, b=b)
            mrrs, ndcgs = [], []
            for qid, qtext in eval_queries:
                tokens = tokenize(qtext)
                if not tokens:
                    continue
                scores = bm25.get_scores(tokens)
                top = np.argsort(scores)[::-1][:50]
                ranked_ids = [pids_sorted[idx] for idx in top]
                relevant = qid_to_relevant[qid]
                mrrs.append(mrr_score(ranked_ids, relevant))
                ndcgs.append(ndcg_at_k(ranked_ids, relevant, k=10))
            grid_mrr[i, j] = float(np.mean(mrrs))
            grid_ndcg[i, j] = float(np.mean(ndcgs))
            print(f"   MRR={grid_mrr[i,j]:.4f}  NDCG@10={grid_ndcg[i,j]:.4f}", flush=True)

    print("\n=== WANDS grid (MRR) ===", flush=True)
    print("       " + "  ".join(f"b={b:.2f}" for b in B_VALUES), flush=True)
    for i, k1 in enumerate(K1_VALUES):
        row = "  ".join(f"{grid_mrr[i,j]:.4f}" for j in range(len(B_VALUES)))
        print(f"k1={k1:.1f}  {row}", flush=True)

    out_json = RESULTS_DIR / "bm25_grid_wands_results.json"
    with out_json.open("w") as f:
        json.dump(
            {
                "dataset": "WANDS (Wayfair, public)",
                "n_products": len(pid_to_name),
                "n_queries": len(eval_queries),
                "doc_length_mean": mean_len,
                "doc_length_std": std_len,
                "k1_values": K1_VALUES,
                "b_values": B_VALUES,
                "mrr_grid": grid_mrr.tolist(),
                "ndcg_grid": grid_ndcg.tolist(),
            },
            f,
            indent=2,
        )
    print(f"Wrote {out_json}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, grid, title in [
        (axes[0], grid_mrr, "MRR"),
        (axes[1], grid_ndcg, "NDCG@10"),
    ]:
        im = ax.imshow(grid, aspect="auto", cmap="viridis", origin="lower")
        ax.set_xticks(range(len(B_VALUES)))
        ax.set_xticklabels([f"{b:.2f}" for b in B_VALUES])
        ax.set_yticks(range(len(K1_VALUES)))
        ax.set_yticklabels([f"{k:.1f}" for k in K1_VALUES])
        ax.set_xlabel("b (length normalization)")
        ax.set_ylabel("k1 (TF saturation)")
        ax.set_title(f"{title} — WANDS public ({len(pid_to_name)} products)")
        for i in range(len(K1_VALUES)):
            for j in range(len(B_VALUES)):
                ax.text(j, i, f"{grid[i,j]:.3f}", ha="center", va="center",
                        color="white" if grid[i,j] < grid.mean() else "black", fontsize=8)
        plt.colorbar(im, ax=ax)
        if 1.2 in K1_VALUES and 0.75 in B_VALUES:
            ax.scatter([B_VALUES.index(0.75)], [K1_VALUES.index(1.2)],
                       marker="x", s=120, color="red", linewidths=2, label="Lucene default")
            ax.legend(loc="lower right")

    fig.suptitle(
        f"BM25Okapi grid — WANDS (Wayfair public e-commerce, "
        f"{len(eval_queries)} judged queries, doc len μ={mean_len:.1f} σ={std_len:.1f})",
        fontsize=11,
    )
    fig.tight_layout()
    out_png = CHARTS_DIR / "bm25_k1_b_heatmap_wands.png"
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"Wrote {out_png}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
