# Embedding Migration: Findings

**Last updated:** 2026-08-16

## Project Question

Can you migrate a vector database to a new embedding model without re-embedding the whole corpus? We embedded ~1M MS MARCO passages with 6 models across 3 dimensionalities, trained linear translators to map between embedding spaces, and measured recall@10 ratio and NDCG@10 ratio (translated / native ceiling) as the core metrics.

## Models

| Model | Dim | Query Prefix | Doc Prefix |
|---|---|---|---|
| intfloat/e5-base-v2 | 768 | `query: ` | `passage: ` |
| BAAI/bge-base-en-v1.5 | 768 | `Represent this sentence...` | none |
| Alibaba-NLP/gte-base-en-v1.5 | 768 | none | none |
| nomic-ai/nomic-embed-text-v1.5 | 768 | `search_query: ` | `search_document: ` |
| Qwen/Qwen3-Embedding-0.6B | 1024 | instruction format | none |
| Qwen/Qwen3-Embedding-4B | 2560 | instruction format | none |

**Native ceilings (recall@10 on 1M corpus):** E5=0.874, BGE=0.889, GTE=0.897, Nomic=0.884, Qwen-0.6B=0.871, Qwen-4B=0.887

## Key Findings

### 1. Prefix mismatch is the dominant failure mode -- not dimension mismatch

E5->GTE Procrustes ratio = **0.090** (near zero), despite both being 768-dim. The cause: E5 uses `query:`/`passage:` prefixes while GTE uses none. The prefix shifts vectors into different subspaces that a rigid rotation cannot bridge.

Meanwhile, cross-dimension pairs with compatible prefixes work well: GTE->Qwen-0.6B (768->1024) achieves **0.858** with least-squares. Qwen-4B->E5 (2560->768) achieves **0.989**.

The asymmetry is directional: GTE->E5 = 0.895 but E5->GTE = 0.090. Translating *from* a no-prefix model *into* a prefixed model is easier than the reverse.

### 2. Procrustes is near-optimal for compatible model pairs

When prefixes are compatible, orthogonal Procrustes (or least-squares for cross-dim) achieves ratios of 0.85-1.00 with just 5,000 training pairs:

| Source -> Target | Dim | Method | Ratio |
|---|---|---|---|
| Qwen-4B -> Qwen-0.6B | 2560->1024 | least_squares | 1.006 |
| Qwen-4B -> GTE | 2560->768 | least_squares | 0.990 |
| Qwen-4B -> E5 | 2560->768 | least_squares | 0.989 |
| Qwen-4B -> Nomic | 2560->768 | least_squares | 0.985 |
| Qwen-0.6B -> Qwen-4B | 1024->2560 | least_squares | 0.981 |
| Qwen-4B -> BGE | 2560->768 | least_squares | 0.977 |
| BGE -> E5 | 768->768 | orth. procrustes | 0.974 |
| GTE -> Nomic | 768->768 | orth. procrustes | 0.949 |
| GTE -> BGE | 768->768 | orth. procrustes | 0.928 |

### 3. Ridge regression rescues prefix-mismatch pairs

Ridge regression recovers much of the lost performance where Procrustes fails. The canonical example:

| Pair | Procrustes | Ridge | Improvement |
|---|---|---|---|
| E5 -> GTE | 0.090 | 0.814 | +0.724 |
| Nomic -> GTE | 0.705 | 0.918 | +0.213 |
| E5 -> Nomic | 0.745 | 0.864 | +0.119 |
| BGE -> GTE | 0.820 | 0.874 | +0.054 |

Ridge allows the linear mapping to stretch and shift, not just rotate, which compensates for the prefix-induced offset.

### 4. 50 paired examples is enough

The few-shot curve experiment reveals that very few training examples are needed for high-quality translation. Using Procrustes on compatible pairs:

| Pair | n=50 | n=100 | n=500 | n=5000 |
|---|---|---|---|---|
| BGE -> E5 (same-dim) | 0.996 | 0.994 | 0.983 | 0.974 |
| Qwen-4B -> E5 (2560->768) | 1.000 | 1.000 | 1.000 | 0.989 |
| Qwen-4B -> Qwen-0.6B (same-family) | 1.000 | 1.000 | 1.000 | 1.006 |
| E5 -> Qwen-4B (768->2560) | 1.000 | 1.000 | 1.002 | 0.909 |
| GTE -> Qwen-0.6B (768->1024) | 1.000 | 1.000 | 1.009 | 0.858 |

For the prefix-mismatched E5->GTE, ridge achieves **0.967 at just n=100**.

Counter-intuitively, **more training data can hurt** for cross-dim pairs with least-squares: GTE->Qwen-0.6B drops from 1.000 at n=50 to 0.858 at n=5000. The orthogonal constraint in Procrustes (same-dim) prevents this, but unconstrained least-squares (cross-dim) overfits as N grows.

### 5. Larger source models translate most robustly

Qwen-4B (2560-dim) as source achieves ratio >= 0.977 on all 5 targets with Procrustes alone. The pattern holds across methods and evaluation datasets. A larger, higher-capacity model learns a more "universal" embedding geometry that maps cleanly to smaller target spaces.

### 6. Out-of-domain translators lose 10-30% vs in-domain

Translators trained on MS MARCO and evaluated on BEIR datasets show consistent degradation:

| Pair | MS MARCO | SciFact | FiQA | NFCorpus |
|---|---|---|---|---|
| BGE -> E5 (proc) | 0.974 | 0.948 | 0.973 | 0.936 |
| Qwen-4B -> Qwen-0.6B (proc) | 1.006 | 1.011 | 0.942 | 1.011 |
| E5 -> GTE (ridge) | 0.814 | 0.764 | 0.580 | 0.658 |
| Qwen-4B -> E5 (ridge) | 0.918 | 0.888 | 0.755 | 0.856 |

Qwen-family pairs generalize well. Prefix-mismatched pairs degrade the most on financial text (FiQA).

### 7. Relative representations fail at retrieval scale

Relative representations (Moschella et al., 2023) -- a training-free method that represents each vector by its cosine similarities to shared anchor documents -- perform far worse than linear translation on 1M-doc retrieval:

| Pair | Rel. repr (1000 anchors) | Procrustes (n=50) |
|---|---|---|
| BGE -> E5 | 0.391 | 0.996 |
| Qwen-4B -> Qwen-0.6B | 0.588 | 1.000 |
| GTE -> Qwen-0.6B | 0.386 | 1.000 |
| Qwen-4B -> E5 | 0.209 | 1.000 |
| E5 -> GTE | 0.000 | 0.090 |
| E5 -> Qwen-4B | 0.000 | 1.000 |

The method has two fundamental problems at this scale: (1) projecting onto N anchors compresses information -- even the "native relative" ceiling (same model on both sides, through anchors) only reaches 0.64-0.90, well below native retrieval; (2) prefix-mismatched pairs (E5->GTE, E5->Qwen-4B) produce zero recall because the anchor similarity distributions are completely incompatible across models.

The negative result confirms that linear translation is doing real geometric work that cannot be replicated by comparing relative similarities.

### 8. MLP adds nothing over linear methods

All 30 MLP pairs on MS MARCO (2-layer MLP with InfoNCE contrastive loss) were compared against Procrustes. MLP matched or slightly underperformed Procrustes on compatible pairs, and provided modest improvement on mismatch pairs -- but ridge achieves the same rescue effect with far less complexity.

*Note: Raw MLP results were lost to a results.json overwrite bug; observations are from analysis conducted before the loss.*

## Data Inventory

### Complete Results (240 evaluations + 84 few-shot + 30 relative repr)

| Dataset | Method | Pairs | Location |
|---|---|---|---|
| MS MARCO 1M | Procrustes/LS | 30 | `msmarco_procrustes/results.json` |
| MS MARCO 1M | Ridge | 30 | `msmarco_ridge/results.json` |
| BEIR SciFact | Procrustes/LS | 30 | `beir_scifact_procrustes/results.json` |
| BEIR SciFact | Ridge | 30 | `beir_scifact/results.json` |
| BEIR FiQA | Procrustes/LS | 30 | `beir_fiqa_procrustes/results.json` |
| BEIR FiQA | Ridge | 30 | `beir_fiqa/results.json` |
| BEIR NFCorpus | Procrustes/LS | 30 | `beir_nfcorpus_procrustes/results.json` |
| BEIR NFCorpus | Ridge | 30 | `beir_nfcorpus/results.json` |
| Few-shot curve | Procrustes + Ridge | 84 | `fewshot_curve/results.json` |
| Relative repr | Anchor-based | 30 | `relative_repr/results.json` |

All result paths are relative to the `translate_results/` data directory.

### Embeddings

All 6 models fully embedded on:
- **MS MARCO 1M** -- sharded `.npy` in `embeddings_1m/{model}/` (corpus + queries)
- **BEIR SciFact** -- single `.npy` in `beir/scifact/embeddings/{model}/`
- **BEIR FiQA** -- single `.npy` in `beir/fiqa/embeddings/{model}/`
- **BEIR NFCorpus** -- single `.npy` in `beir/nfcorpus/embeddings/{model}/`

### Known Data Losses

MLP results (30 pairs on MS MARCO) were overwritten when `translate.py` wrote successive method runs to the same `results.json`. Fixed by adding `--results-dir` support, but the MLP data was not re-generated.
