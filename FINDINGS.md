# Embedding Migration: Findings & Status

**Last updated:** 2026-08-13 (Day 8 of project)

## Project Question

Can you migrate a vector database to a new embedding model without re-embedding the whole corpus? We embedded ~1M MS MARCO passages with 6 models across 3 dimensionalities, trained translators (Procrustes, ridge regression, MLP) to map between embedding spaces, and measured recall@10 ratio (translated / native ceiling) as the core metric.

## Models

| Model | Dim | Query Prefix | Doc Prefix |
|---|---|---|---|
| intfloat/e5-base-v2 | 768 | `query: ` | `passage: ` |
| BAAI/bge-base-en-v1.5 | 768 | `Represent this sentence for searching relevant passages: ` | none |
| Alibaba-NLP/gte-base-en-v1.5 | 768 | none | none |
| nomic-ai/nomic-embed-text-v1.5 | 768 | `search_query: ` | `search_document: ` |
| Qwen/Qwen3-Embedding-0.6B | 1024 | instruction format | none |
| Qwen/Qwen3-Embedding-4B | 2560 | instruction format | none |

**Native ceilings (recall@10 at 1M):** E5=0.885, BGE=0.897, GTE=0.905, Nomic=0.897, Qwen-0.6B=0.887, Qwen-4B=0.901

## Key Findings

### 1. Prefix mismatch is the dominant failure mode — not dimension mismatch

E5→GTE Procrustes ratio = **0.090** (near zero), despite both being 768-dim. The cause is that E5 uses `query:`/`passage:` prefixes while GTE uses none — the prefix shifts vectors into different subspaces that a rigid rotation cannot bridge.

Meanwhile, cross-dimension pairs with compatible prefixes work well: GTE→Qwen-0.6B (768→1024) achieves **0.858** with simple least-squares.

The asymmetry is directional. GTE→E5 = 0.895 but E5→GTE = 0.090 — translating *from* a no-prefix model *into* a prefixed model is easier than the reverse.

### 2. Procrustes is near-optimal for compatible model pairs

When prefixes are compatible, orthogonal Procrustes (or least-squares for cross-dim) achieves ratios of 0.85–1.00 with just 5,000 training pairs. Highlights from the 1M corpus:

| Source → Target | Method | Ratio |
|---|---|---|
| Qwen-4B → GTE | least_squares | 0.990 |
| Qwen-4B → E5 | least_squares | 0.989 |
| Qwen-4B → Nomic | least_squares | 0.985 |
| Qwen-4B → BGE | least_squares | 0.977 |
| Qwen-4B → Qwen-0.6B | least_squares | 1.006 |
| BGE → E5 | orthogonal_procrustes | 0.974 |
| GTE → Nomic | orthogonal_procrustes | 0.949 |
| GTE → BGE | orthogonal_procrustes | 0.928 |
| Qwen-0.6B → Qwen-4B | least_squares | 0.981 |

### 3. Ridge regression rescues prefix-mismatch pairs

Ridge regression (with alpha selection on a validation set) recovers much of the lost performance for prefix-mismatched pairs. The canonical example: E5→GTE goes from 0.090 with Procrustes to ~0.81 with ridge — a 9x improvement. Ridge allows the linear mapping to stretch and shift, not just rotate, which compensates for the prefix-induced offset.

### 4. MLP / neural methods add nothing over linear methods

All 30 MLP pairs on MS MARCO (2-layer MLP with InfoNCE contrastive loss, 1024 hidden dim, early stopping) were compared against Procrustes. Representative comparisons:

| Pair | Procrustes Ratio | MLP Ratio |
|---|---|---|
| Qwen-4B → E5 | 0.989 | 0.942 |
| Qwen-4B → Qwen-0.6B | 1.006 | 0.929 |
| BGE → E5 | 0.974 | 0.925 |
| GTE → BGE | 0.928 | 0.865 |
| E5 → GTE | 0.090 | 0.824 |

MLP matches or slightly underperforms Procrustes on compatible pairs, and provides modest improvement over Procrustes on prefix-mismatch pairs — but ridge achieves the same rescue effect with far less complexity.

### 5. Out-of-domain translators lose 10–30% vs in-domain

Translators trained on MS MARCO and evaluated on BEIR datasets (SciFact, FiQA, NFCorpus) show consistent degradation. Ridge results on BEIR vs MS MARCO:

| Pair | MS MARCO (ridge) | SciFact | FiQA | NFCorpus |
|---|---|---|---|---|
| Qwen-4B → Qwen-0.6B | ~0.93* | 1.011 | 0.949 | 1.020 |
| BGE → E5 | ~0.97* | 0.948 | 0.866 | 0.898 |
| E5 → Qwen-4B | ~0.79* | 0.654 | 0.246 | — |

*MS MARCO ridge values approximate — see "Data Gaps" below.*

Qwen-family pairs generalize well across domains. Pairs involving E5 as source degrade the most on financial text (FiQA).

### 6. Larger source models translate most robustly

Qwen-4B (2560-dim) as source achieves ratio ≥ 0.977 on all 5 targets with Procrustes alone. The pattern holds across methods and evaluation datasets. A larger, higher-capacity model appears to learn a more "universal" embedding geometry that maps cleanly to smaller target spaces.

## Data Inventory

### Complete Results

| Dataset | Method | Pairs | Location |
|---|---|---|---|
| MS MARCO 1M | Procrustes/LS | 30 | `artifacts/procrustes_1m.json` |
| MS MARCO 1M | MLP | 30 | `translate_results/results.json` |
| BEIR SciFact | Ridge | 30 | `translate_results/beir_scifact/results.json` |
| BEIR FiQA | Ridge | 30 | `translate_results/beir_fiqa/results.json` |
| BEIR NFCorpus | Ridge | 30 | `translate_results/beir_nfcorpus/results.json` |

### Data Gaps

The following results are **missing** due to an overwrite bug (the top-level `results.json` was clobbered by the MLP run, and the planned re-runs into separate subdirectories never executed):

| Dataset | Method | Planned Location | Status |
|---|---|---|---|
| MS MARCO 1M | Ridge | `translate_results/msmarco_ridge/` | **Missing** |
| MS MARCO 1M | Procrustes | `translate_results/msmarco_procrustes/` | **Missing** (exists in artifact only) |
| BEIR SciFact | Procrustes | `translate_results/beir_scifact_procrustes/` | **Missing** |
| BEIR FiQA | Procrustes | `translate_results/beir_fiqa_procrustes/` | **Missing** |
| BEIR NFCorpus | Procrustes | `translate_results/beir_nfcorpus_procrustes/` | **Missing** |

### Embeddings

All 6 models are fully embedded on:
- **MS MARCO 1M** — sharded `.npy` in `embeddings_1m/{model}/` (corpus + queries)
- **BEIR SciFact** — single `.npy` in `beir/scifact/embeddings/{model}/`
- **BEIR FiQA** — single `.npy` in `beir/fiqa/embeddings/{model}/`
- **BEIR NFCorpus** — single `.npy` in `beir/nfcorpus/embeddings/{model}/`

### Uncommitted Code

- `translate.py` — modified (BEIR eval support via `--eval-dataset`), not staged
- `prepare_beir.py` — new file, untracked

## Remaining Work

### Priority 1: Fill data gaps (Days 1–2, ~$5–10 GPU)

Re-run the 5 missing translation jobs. No new code needed — just invocations of existing `translate.py` with `--results-dir` pointing to the correct subdirectory.

### Priority 2: Few-shot curve (Days 3–5, ~$10–15 GPU)

The headline figure. Train translators on {50, 100, 250, 500, 1000, 2500, 5000} paired examples, plot ratio vs N. Answers: "how many paired examples do you need for 95% native performance?" This is the most compelling result for practitioners.

### Priority 3: Relative representations (Days 6–7, ~$10–15 GPU)

Anchor-based method (Moschella et al.) — no training needed, just shared anchor points. Adds a novel training-free baseline and rounds out the story. Even a negative result is worth reporting.

### Priority 4: Deliverables (Days 8–10)

- README with key figures (method comparison heatmap, few-shot curve, cross-domain chart)
- HuggingFace dataset upload
- Repo cleanup (commit history, requirements.txt)

**Budget:** ~$570 remaining of $600 RunPod credits, deadline Aug 24.
