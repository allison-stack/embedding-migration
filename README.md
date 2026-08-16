# Embedding Migration

## The Problem

Companies and applications store millions of vector embeddings — numerical representations of text that power semantic search. When a better embedding model becomes available, switching to it normally requires re-computing every vector in the database, which can take hours to days and costs significant compute. This project investigates whether a simple learned linear mapping can **translate** old embeddings into the new model's space, preserving search quality while avoiding a full re-embedding.

Inspired by [Jha et al., "Harnessing the Universal Geometry of Embeddings" (2025)](https://arxiv.org/abs/2505.12540), we embedded ~1 million passages with 6 different models, trained linear translators between all 30 ordered pairs, and measured how much retrieval quality is preserved.

## Key Takeaways

- **Linear translation preserves 85–100% of search quality** for most model pairs, using only a matrix multiply on existing embeddings
- **You only need ~50–100 example documents** embedded with both models to learn the mapping
- **The main risk is prefix mismatch** (how models tag queries vs. documents), not architecture or dimension differences
- **Translation takes seconds; re-embedding a million documents takes hours**

## Results

### 50 paired examples is enough

Linear translation achieves 95–100% of native retrieval quality with as few as 50 aligned document pairs. For compatible model pairs (similar prefix conventions), Procrustes at n=50 matches or exceeds n=5000. The left panel shows Procrustes/least-squares; the right shows Ridge regression, which rescues the prefix-mismatched E5→GTE pair (red line) to 0.97 at just n=100.

![Few-shot learning curve](figures/fewshot_curve.png)

### Prefix mismatch is the real obstacle, not dimension mismatch

E5→GTE (both 768-dim) scores only 0.09 with Procrustes because E5 uses `query:`/`passage:` prefixes while GTE uses none — the prefix shifts vectors into incompatible subspaces. Meanwhile, GTE→Qwen-0.6B (768→1024, a dimension change) scores 0.86. Ridge regression compensates for prefix offsets: E5→GTE jumps from 0.09 to 0.81.

In the heatmaps below, each cell shows the recall@10 ratio (translated / native) for a source→target pair. Green = good (≥0.90), red = poor (<0.50). The bright red E5→GTE cell in the left panel turns green in the right.

![Heatmap: Procrustes vs Ridge](figures/heatmap_procrustes_vs_ridge.png)

### Method comparison

| Method | Best for | Top recall ratio | Prefix-mismatch |
|---|---|---|---|
| Orthogonal Procrustes | Same-dim, compatible prefixes | 0.97 (BGE→E5) | 0.09 (E5→GTE) |
| Least-squares | Cross-dim, compatible prefixes | 1.01 (Qwen-4B→0.6B) | — |
| Ridge regression | Prefix-mismatched pairs | 0.96 (BGE→E5) | 0.81 (E5→GTE) |
| MLP (InfoNCE)\* | Not recommended | 0.94 (Qwen-4B→E5) | 0.82 (E5→GTE) |
| Relative repr (1000 anchors) | Not recommended | 0.59 (Qwen-4B→0.6B) | 0.00 (E5→GTE) |

\*MLP raw results were lost to a file-overwrite bug; values are from pre-loss analysis. The MLP did not outperform linear methods — improving the architecture is future work.

In the figure below, Procrustes/LS (blue) and Ridge (orange) are compared against training-free relative representations (gray). The dashed line marks 95% of native quality.

![Method comparison](figures/method_comparison.png)

### Cross-domain generalization

Translators trained on MS MARCO (web search passages) and evaluated on three BEIR benchmarks — SciFact (scientific claims), FiQA (financial Q&A), and NFCorpus (medical abstracts). Same-family pairs (Qwen-4B→0.6B) generalize well across all domains; prefix-mismatched pairs degrade most on out-of-domain financial text.

![Cross-domain generalization](figures/cross_domain_beir.png)

## Practical Guide: Which Method Should I Use?

| Your situation | Recommended method | Expected quality | Training data needed |
|---|---|---|---|
| Same prefix conventions, same dimensions | Orthogonal Procrustes | 92–100% of native | 50 paired docs |
| Same prefix conventions, different dimensions | Least-squares | 86–100% of native | 50 paired docs |
| Different prefix conventions | Ridge regression | 81–92% of native | 100 paired docs |
| Want training-free (no paired examples) | Relative representations | Not recommended (<60%) | N/A |

**"Paired docs"** means: take a small sample of your documents, embed them with *both* the old and new model, and use these aligned pairs to learn the mapping. You do *not* need labeled relevance judgments.

## Cost Comparison

On an NVIDIA RTX 2000 Ada (16 GB), embedding 1M passages:

| Model | Embedding time (1M docs) | Translation time (learn + apply) |
|---|---|---|
| E5-base-v2 (768-dim) | ~11 min | <1 min |
| BGE-base-en-v1.5 (768-dim) | ~11 min | <1 min |
| GTE-base-en-v1.5 (768-dim) | ~15 min | <1 min |
| Nomic-embed-text-v1.5 (768-dim) | ~16 min | <1 min |
| Qwen3-Embedding-0.6B (1024-dim) | ~60 min | <2 min |
| Qwen3-Embedding-4B (2560-dim) | ~5.2 hours | <16 min |

Translation is 10–20x faster than re-embedding, and the gap grows with model size.

## Experimental Setup

### Models

| Model | Dim | Prefix | Description |
|---|---|---|---|
| intfloat/e5-base-v2 | 768 | `query: ` / `passage: ` | Prefixes for query vs. document text |
| BAAI/bge-base-en-v1.5 | 768 | query instruction only | Long instruction prepended to queries |
| Alibaba-NLP/gte-base-en-v1.5 | 768 | none | No special formatting |
| nomic-ai/nomic-embed-text-v1.5 | 768 | `search_query: ` / `search_document: ` | Separate query and document prefixes |
| Qwen/Qwen3-Embedding-0.6B | 1024 | instruction format | Task-specific prompt template |
| Qwen/Qwen3-Embedding-4B | 2560 | instruction format | Task-specific prompt template |

**What are prefixes?** Many embedding models expect text to be tagged with a prefix like `query: ` or `passage: ` to signal whether it's a search query or a document. Models that use different prefix conventions (or none at all) create embedding spaces that are geometrically harder to align.

### Datasets and Metrics

- **Corpus**: 1,000,000 MS MARCO v1 passages, 500 queries, 534 relevance judgments
- **Metrics**: recall@10 ratio (translated recall / native ceiling) and NDCG@10 ratio
- **Training**: 5,000 paired document embeddings (source + target) plus all query embeddings
- **Cross-domain**: BEIR SciFact (5,183 docs), FiQA (57,638 docs), NFCorpus (3,633 docs)
- **Raw results**: [allisonzz/embedding-migration-results](https://huggingface.co/datasets/allisonzz/embedding-migration-results) on HuggingFace (354 evaluations)

**What is recall@10?** For each search query, we check whether the relevant document appears in the top 10 results. The *ratio* compares translated performance to what the new model achieves natively — a ratio of 0.95 means translation preserves 95% of the new model's search quality.

**What is NDCG@10?** Normalized Discounted Cumulative Gain — like recall, but also considers *where* in the top 10 the relevant document appears. A relevant document at position 1 scores higher than one at position 10.

## Methods

- **Orthogonal Procrustes**: Finds the best rotation matrix between two embedding spaces of the same dimension. Preserves distances and angles — a rigid alignment. Fast (SVD-based), works with very few examples.
- **Least-squares**: Finds the best linear mapping when dimensions differ (e.g., 768→1024). Allows stretching, not just rotation.
- **Ridge regression**: Like least-squares but with regularization that prevents overfitting. The regularization also compensates for prefix-induced offsets, making it the best choice for prefix-mismatched pairs.
- **Relative representations** ([Moschella et al., 2023](https://arxiv.org/abs/2209.15430)): Training-free method that re-represents each vector by its similarities to shared anchor documents. Theoretically appealing but performs poorly at retrieval scale — the anchor projection loses too much information.
- **MLP (InfoNCE)**: 2-layer neural network with contrastive loss. Tested but did not outperform linear methods, likely because the inter-model mapping is approximately linear. Improving the architecture (deeper networks, better loss functions) is future work.

## Limitations

- **English text retrieval only** — all 6 models are English; behavior on multilingual embeddings is untested
- **Base-size models only** — largest model is Qwen-4B (2560-dim); no 7B+ models tested
- **Single train/test split** — results do not include confidence intervals
- **Cross-domain degradation** — translators trained on web search text (MS MARCO) lose 5–30% on out-of-domain text for compatible pairs, and up to 50%+ for prefix-mismatched pairs on financial text (FiQA)
- **Requires access to both models** — you need to embed a small sample with both old and new models to learn the mapping

## Related Work

- **Jha et al., 2025** — ["Harnessing the Universal Geometry of Embeddings"](https://arxiv.org/abs/2505.12540): Demonstrates that different embedding models share underlying geometric structure, enabling cross-model translation via optimal transport and Gromov-Wasserstein alignment. Our work uses simpler linear methods (Procrustes, Ridge) and focuses on the practical question of retrieval quality preservation at scale.
- **Moschella et al., 2023** — ["Relative Representations Enable Zero-Shot Latent Space Communication"](https://arxiv.org/abs/2209.15430): Proposes relative representations as a model-agnostic embedding alignment method. We implement this as a baseline and find it underperforms linear translation for retrieval.
- **Backward-compatible training**: Some model families (e.g., OpenAI's `text-embedding-3-*`) are designed to be compatible across versions. Our work addresses the general case where models are not designed for compatibility.

## Repository Structure

```
embedding-migration/
  prepare_corpus.py      # Convert MS MARCO to parquet + manifest
  prepare_corpus_1m.py   # Scale corpus to 1M passages
  prepare_beir.py        # Convert BEIR datasets to parquet + manifest
  embed.py               # Embed corpus/queries with any HF model
  sanity_checks.py       # Pre-flight checks before embedding
  eval_retrieval.py      # Compute native recall@10 and NDCG@10 ceilings
  translate.py           # Train translators (Procrustes, Ridge, MLP) and evaluate
  fewshot_curve.py       # Few-shot learning curve experiment
  relative_repr.py       # Relative representations (Moschella et al.) baseline
  make_figures.py        # Generate all figures from results
  FINDINGS.md            # Detailed findings and data inventory
  figures/               # Generated PNG figures
```

## Usage

### Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### Prepare corpus

```bash
python prepare_corpus_1m.py          # MS MARCO 1M subset
python prepare_beir.py               # BEIR datasets
```

### Embed

```bash
python embed.py --model intfloat/e5-base-v2 \
    --input data/corpus_1m/corpus.parquet \
    --output data/embeddings_1m/intfloat_e5-base-v2 \
    --prefix-type doc --batch-size 256
```

### Translate and evaluate

```bash
# All 30 pairs with Procrustes/least-squares
python translate.py --method procrustes --results-dir results/msmarco_procrustes

# Ridge regression
python translate.py --method ridge --results-dir results/msmarco_ridge

# Cross-domain evaluation
python translate.py --method ridge --eval-dataset scifact --results-dir results/beir_scifact

# Few-shot learning curve
python fewshot_curve.py --train-sizes 50 100 250 500 1000 2500 5000

# Relative representations (training-free baseline)
python relative_repr.py --anchor-sizes 50 100 250 500 1000
```

## Critical Invariant

**Row N = document N.** The `.npy` embedding files have no ID column — alignment depends on the parquet being in the same order it was during embedding. `prepare_corpus.py` refuses to run if a manifest already exists, and `embed.py` checks the hash. Never regenerate the corpus after embeddings exist.

## Requirements

- Python 3.10+
- PyTorch 2.0+ with CUDA
- ~50 GB disk for 1M embeddings across 6 models
- GPU with 16+ GB VRAM for embedding (24 GB recommended for Qwen-4B)
