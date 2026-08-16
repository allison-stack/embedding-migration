"""
relative_repr.py

Relative representations (Moschella et al., 2023): a training-free method
for cross-model embedding comparison. Each vector is re-represented as its
cosine similarities to a shared set of anchor documents, producing a
common N-dimensional space regardless of original dimensionality.

Usage:
    python relative_repr.py
    python relative_repr.py --anchor-sizes 50 100 250 500 1000
    python relative_repr.py --pairs bge-e5 e5-gte qwen4b-e5
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from translate import (
    EMBED_DIR, CORPUS_DIR, MODELS,
    load_embeddings, normalize, recall_at_k, ndcg_at_k, eval_metrics,
    model_slug, _emb_cache,
)

RESULTS_DIR = Path("/workspace/data/translate_results/relative_repr")

REPRESENTATIVE_PAIRS = [
    ("BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2"),
    ("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5"),
    ("Alibaba-NLP/gte-base-en-v1.5", "Qwen/Qwen3-Embedding-0.6B"),
    ("Qwen/Qwen3-Embedding-4B", "intfloat/e5-base-v2"),
    ("intfloat/e5-base-v2", "Qwen/Qwen3-Embedding-4B"),
    ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B"),
]

PAIR_ALIASES = {
    "bge-e5":     ("BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2"),
    "e5-gte":     ("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5"),
    "gte-qwen06": ("Alibaba-NLP/gte-base-en-v1.5", "Qwen/Qwen3-Embedding-0.6B"),
    "qwen4b-e5":  ("Qwen/Qwen3-Embedding-4B", "intfloat/e5-base-v2"),
    "e5-qwen4b":  ("intfloat/e5-base-v2", "Qwen/Qwen3-Embedding-4B"),
    "qwen4b-qwen06": ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B"),
}

DEFAULT_ANCHOR_SIZES = [50, 100, 250, 500, 1000]


def cosine_similarity_to_anchors(vectors, anchors):
    """Compute cosine similarity of each vector to each anchor. GPU-accelerated.

    Args:
        vectors: (M, D) normalized embeddings
        anchors: (N, D) normalized anchor embeddings

    Returns:
        (M, N) similarity matrix
    """
    v = torch.from_numpy(vectors).cuda()
    a = torch.from_numpy(anchors).cuda()
    # vectors are already L2-normalized, so dot product = cosine similarity
    sims = (v @ a.T).cpu().numpy()
    del v, a
    return sims


def run_relative_repr(source, target, anchor_sizes, seed=42):
    """Run relative representation evaluation for one pair across anchor sizes."""
    print(f"\n{'#'*70}")
    print(f"  {source} -> {target}")
    print(f"{'#'*70}")

    src_docs = normalize(load_embeddings(source, "corpus"))
    src_queries = normalize(load_embeddings(source, "queries"))
    tgt_docs = normalize(load_embeddings(target, "corpus"))
    tgt_queries = normalize(load_embeddings(target, "queries"))

    n_docs = src_docs.shape[0]
    qrels_df = pd.read_parquet(CORPUS_DIR / "qrels.parquet")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_docs)

    max_anchors = max(anchor_sizes)
    # Reserve anchor docs from the front of the permutation,
    # use the rest as the retrieval corpus
    anchor_pool = perm[:max_anchors]
    test_idx = perm[max_anchors:]

    test_set = set(test_idx.tolist())
    test_idx_list = test_idx.tolist()
    old_to_new = {old: new for new, old in enumerate(test_idx_list)}
    test_qrels = qrels_df[qrels_df["corpus_row"].isin(test_set)].copy()
    test_qrels["corpus_row"] = test_qrels["corpus_row"].map(old_to_new)
    test_qrels = test_qrels.dropna(subset=["corpus_row"])
    test_qrels["corpus_row"] = test_qrels["corpus_row"].astype(int)

    # Native ceiling: target queries vs target docs (both in native space)
    tgt_test_docs = tgt_docs[test_idx]
    recall_native, ndcg_native = eval_metrics(tgt_queries, tgt_test_docs, test_qrels, k=10)
    n_test_queries = test_qrels["query_row"].nunique()
    print(f"  native ceiling: recall={recall_native:.5f} ndcg={ndcg_native:.5f} ({n_test_queries} queries, {len(test_idx)} test docs)")

    results = []
    for n_anchors in sorted(anchor_sizes):
        t0 = time.time()

        anchor_idx = anchor_pool[:n_anchors]

        # Get anchor embeddings from each model
        src_anchor_embs = src_docs[anchor_idx]   # (n_anchors, src_dim)
        tgt_anchor_embs = tgt_docs[anchor_idx]   # (n_anchors, tgt_dim)

        # Relative representations: cosine sim to anchors
        # Source queries -> similarities to source anchors
        rel_src_queries = cosine_similarity_to_anchors(src_queries, src_anchor_embs)
        # Target test docs -> similarities to target anchors
        rel_tgt_docs = cosine_similarity_to_anchors(tgt_test_docs, tgt_anchor_embs)

        # L2-normalize the relative representations for cosine retrieval
        rel_src_queries = normalize(rel_src_queries)
        rel_tgt_docs = normalize(rel_tgt_docs)

        compute_time = time.time() - t0

        # Recall and NDCG on relative representations
        recall_rel, ndcg_rel = eval_metrics(rel_src_queries, rel_tgt_docs, test_qrels, k=10)
        ratio = recall_rel / recall_native if recall_native > 0 else 0.0
        ndcg_ratio = ndcg_rel / ndcg_native if ndcg_native > 0 else 0.0

        # Also compute "native relative" ceiling (both from target model)
        rel_tgt_queries = cosine_similarity_to_anchors(tgt_queries, tgt_anchor_embs)
        rel_tgt_queries = normalize(rel_tgt_queries)
        recall_native_rel, ndcg_native_rel = eval_metrics(rel_tgt_queries, rel_tgt_docs, test_qrels, k=10)
        native_rel_ratio = recall_native_rel / recall_native if recall_native > 0 else 0.0
        ndcg_native_rel_ratio = ndcg_native_rel / ndcg_native if ndcg_native > 0 else 0.0

        total_time = time.time() - t0

        print(f"  anchors={n_anchors:>5}  cross-model={ratio:.5f}  ndcg={ndcg_ratio:.5f}  "
              f"native-rel={native_rel_ratio:.5f}  "
              f"(recall={recall_rel:.5f}  native-rel-recall={recall_native_rel:.5f}  "
              f"native={recall_native:.5f})  {total_time:.1f}s")

        results.append({
            "source": source,
            "target": target,
            "method": "relative_repr",
            "n_anchors": n_anchors,
            "src_dim": src_docs.shape[1],
            "tgt_dim": tgt_docs.shape[1],
            "recall@10_cross_model": round(recall_rel, 5),
            "recall@10_native_relative": round(recall_native_rel, 5),
            "recall@10_native_target": round(recall_native, 5),
            "ratio_cross_model": round(ratio, 5),
            "ratio_native_relative": round(native_rel_ratio, 5),
            "ndcg@10_cross_model": round(ndcg_rel, 5),
            "ndcg@10_native_relative": round(ndcg_native_rel, 5),
            "ndcg@10_native_target": round(ndcg_native, 5),
            "ndcg_ratio_cross_model": round(ndcg_ratio, 5),
            "ndcg_ratio_native_relative": round(ndcg_native_rel_ratio, 5),
            "compute_time_s": round(total_time, 3),
            "seed": seed,
        })

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-sizes", type=int, nargs="+", default=DEFAULT_ANCHOR_SIZES)
    ap.add_argument("--pairs", type=str, nargs="+", default=None)
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.pairs is None or args.pairs == ["all"]:
        pairs = REPRESENTATIVE_PAIRS
    else:
        pairs = []
        for alias in args.pairs:
            if alias in PAIR_ALIASES:
                pairs.append(PAIR_ALIASES[alias])
            else:
                raise ValueError(f"Unknown pair alias: {alias}. Choose from: {list(PAIR_ALIASES.keys())}")

    all_results = []
    for src, tgt in pairs:
        _emb_cache.clear()
        results = run_relative_repr(src, tgt, args.anchor_sizes, seed=args.seed)
        all_results.extend(results)

    out_json = results_dir / "results.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_json}")

    if all_results:
        out_csv = results_dir / "results.csv"
        keys = ["source", "target", "n_anchors",
                "recall@10_cross_model", "recall@10_native_relative",
                "recall@10_native_target", "ratio_cross_model",
                "ratio_native_relative",
                "ndcg@10_cross_model", "ndcg@10_native_relative",
                "ndcg@10_native_target", "ndcg_ratio_cross_model",
                "ndcg_ratio_native_relative", "compute_time_s"]
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_results)
        print(f"CSV saved to {out_csv}")


if __name__ == "__main__":
    main()
