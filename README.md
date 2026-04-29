# tantivy-bm25-issue-401-data

Companion code and data for the comment posted on
[quickwit-oss/tantivy#401](https://github.com/quickwit-oss/tantivy/issues/401):
*"A class of search workloads where the default BM25 length-norm breaks
structurally: short-text catalog search."*

The comment argues that the inherited Lucene defaults (`k1=1.2, b=0.75`)
are theoretically miscalibrated for catalogs with short, narrowly-distributed
document lengths (e-commerce product titles, movies, named entities,
etc.) and provides empirical evidence from a 35-configuration BM25Okapi
grid search across two independent short-text e-commerce corpora.

## Headline result

| Corpus | σ/μ | Best `b` (MRR) | Best `k1` (MRR) | MRR best | MRR Lucene defaults | Δ MRR |
|---|---:|---:|---:|---:|---:|---:|
| A — Spanish grocery (anonymous, 4,326 products, 500 judged queries) | 0.26 | **0.0** | irrelevant | 0.6165 | 0.6120 | +0.45 pp (+0.7%) |
| B — WANDS public (Wayfair furniture, 42,994 products, 379 judged queries) | 0.52 | **0.5** | **0.5** | 0.6451 | 0.6191 | **+2.60 pp (+4.2%)** |

![BM25 grid heatmap, two corpora × two metrics](charts/bm25_grid_combined.png)

Both corpora reject the Lucene defaults. The optimal `b` correlates
inversely with σ/μ.

## What this repo contains

| Path | What |
|---|---|
| `bm25_grid_wands.py` | Reproducible BM25Okapi grid search on the public WANDS dataset. |
| `build_combined_chart.py` | Builds the 2×2 heatmap from both corpora's results. |
| `download_wands.sh` | Helper to fetch WANDS CSVs from upstream. |
| `results/bm25_grid_wands_results.json` | Full grid output for Corpus B (WANDS). |
| `results/corpus_a_aggregated_results.json` | Aggregate metrics for Corpus A (the Spanish grocery catalog). Raw catalog and queries are not included; only doc-count, query-count, length statistics, and the MRR / NDCG@10 grids over (k1, b) — the same numbers cited in the comment. |
| `charts/bm25_grid_combined.png` | The 2×2 heatmap referenced from the issue comment. |

## Reproducing Corpus B (WANDS)

```bash
# Requires Python 3.10+
pip install rank_bm25 numpy matplotlib

./download_wands.sh
python bm25_grid_wands.py
python build_combined_chart.py
```

`download_wands.sh` pulls `product.csv`, `query.csv`, and `label.csv`
from [wayfair/WANDS](https://github.com/wayfair/WANDS) (MIT-licensed)
into `./wands_data/`. The grid runs in roughly 4–6 minutes on a recent
laptop CPU.

The script indexes the `product_name` field only (intentional: the
short-title experiment is the apples-to-apples comparison with
Corpus A's `display_name` field). Relevance ground truth uses the
`Exact` judgments from WANDS.

## Reproducing Corpus A

Corpus A is a private Spanish grocery e-commerce catalog. The raw
catalog and human-judged query set are not redistributable. Aggregate
metrics (the same numbers cited in the issue comment) are included
in `results/corpus_a_aggregated_results.json` for verification.

The methodology is identical to `bm25_grid_wands.py` — same
tokenization (lowercase + accent stripping + punctuation-to-space),
same metrics (MRR, NDCG@10), same grid (k1 ∈ {0.3, 0.5, 0.7, 1.0,
1.2, 1.5, 2.0} × b ∈ {0.0, 0.25, 0.5, 0.75, 1.0}), same scorer
(`rank_bm25.BM25Okapi`).

## Methodology notes

- **Scorer:** `rank_bm25.BM25Okapi` (Python implementation of the
  classical Robertson–Walker formulation with explicit k1, b
  parameters). We did not implement BM25 ourselves; the goal is
  parameter-sensitivity analysis, not a new scoring variant.
- **Indexing:** single text field per document (the short title
  field). No concatenation with descriptions or attributes — that
  would conflate the length-normalization question with the
  field-weighting question.
- **Ground truth:** binary relevance. WANDS labels treated as
  Exact = relevant, all others = not relevant. Corpus A uses a
  human-curated golden set of top-clicked queries with relevant
  product IDs.
- **Metrics:** MRR (top-1 sensitive) and NDCG@10 (top-10 weighted).
  Both reported because their disagreement is itself informative
  when the parameter calibration is structurally inappropriate.

## License

MIT. See `LICENSE`.

The WANDS dataset is separately licensed under MIT by Wayfair LLC.
See https://github.com/wayfair/WANDS.

## References

- Robertson, S. E., & Walker, S. (1994). *Some Simple Effective
  Approximations to the 2-Poisson Model for Probabilistic Weighted
  Retrieval*. SIGIR 1994, 232–241.
- Robertson, S. E., & Zaragoza, H. (2009). *The Probabilistic
  Relevance Framework: BM25 and Beyond*. Foundations and Trends in
  Information Retrieval, 3(4), 333–389.
- Trotman, A., Puurula, A., & Burgess, B. (2014). *Improvements to
  BM25 and Language Models Examined*. ADCS 2014, 58–66 (Best Paper).
- Kamphuis, C., de Vries, A. P., Boytsov, L., & Lin, J. (2020).
  *Which BM25 Do You Mean? A Large-Scale Reproducibility Study of
  Scoring Variants*. ECIR 2020.
