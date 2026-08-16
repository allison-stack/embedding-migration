"""
fewshot_curve.py

Measure how recall ratio scales with the number of paired training examples.
Answers: "how many aligned documents do you need for 95% native performance?"

Loads embeddings once per pair, then loops over train sizes to avoid redundant I/O.

Usage:
    python fewshot_curve.py
    python fewshot_curve.py --train-sizes 50 100 250 500 1000 2500 5000
    python fewshot_curve.py --pairs e5-bge e5-gte gte-qwen06 qwen4b-e5
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from translate import (
    EMBED_DIR, CORPUS_DIR, MODELS,
    load_embeddings, normalize, recall_at_k, ndcg_at_k, eval_metrics,
    fit_procrustes, fit_ridge,
    model_slug, _emb_cache,
)

RESULTS_DIR = Path("/workspace/data/translate_results/fewshot_curve")

REPRESENTATIVE_PAIRS = [
    ("BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2"),           # easy, same-dim, compatible prefix
    ("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5"),    # hard, prefix mismatch
    ("Alibaba-NLP/gte-base-en-v1.5", "Qwen/Qwen3-Embedding-0.6B"),  # cross-dim 768→1024
    ("Qwen/Qwen3-Embedding-4B", "intfloat/e5-base-v2"),         # cross-dim 2560→768, best source
    ("intfloat/e5-base-v2", "Qwen/Qwen3-Embedding-4B"),         # cross-dim 768→2560, worst source
    ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B"),  # same-family cross-dim
]

PAIR_ALIASES = {
    "bge-e5":     ("BAAI/bge-base-en-v1.5", "intfloat/e5-base-v2"),
    "e5-gte":     ("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5"),
    "gte-qwen06": ("Alibaba-NLP/gte-base-en-v1.5", "Qwen/Qwen3-Embedding-0.6B"),
    "qwen4b-e5":  ("Qwen/Qwen3-Embedding-4B", "intfloat/e5-base-v2"),
    "e5-qwen4b":  ("intfloat/e5-base-v2", "Qwen/Qwen3-Embedding-4B"),
    "qwen4b-qwen06": ("Qwen/Qwen3-Embedding-4B", "Qwen/Qwen3-Embedding-0.6B"),
}

DEFAULT_TRAIN_SIZES = [50, 100, 250, 500, 1000, 2500, 5000]


def run_fewshot(source, target, train_sizes, methods=("procrustes", "ridge"),
                val_frac=0.2, seed=42):
    """Run all train sizes for one pair, reusing loaded embeddings."""
    print(f"\n{'#'*70}")
    print(f"  Loading: {source} → {target}")
    print(f"{'#'*70}")

    src_docs = load_embeddings(source, "corpus")
    src_queries = load_embeddings(source, "queries")
    tgt_docs = load_embeddings(target, "corpus")
    tgt_queries = load_embeddings(target, "queries")

    n_docs = src_docs.shape[0]
    src_dim = src_docs.shape[1]
    tgt_dim = tgt_docs.shape[1]
    qrels_df = pd.read_parquet(CORPUS_DIR / "qrels.parquet")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_docs)

    max_train = max(train_sizes)
    test_idx = perm[max_train:]
    test_set = set(test_idx.tolist())
    test_idx_list = test_idx.tolist()
    old_to_new = {old: new for new, old in enumerate(test_idx_list)}
    test_qrels = qrels_df[qrels_df["corpus_row"].isin(test_set)].copy()
    test_qrels["corpus_row"] = test_qrels["corpus_row"].map(old_to_new)
    test_qrels = test_qrels.dropna(subset=["corpus_row"])
    test_qrels["corpus_row"] = test_qrels["corpus_row"].astype(int)

    tgt_test_docs = tgt_docs[test_idx]

    # Native ceiling (computed once — same test set for all train sizes)
    recall_native, ndcg_native = eval_metrics(tgt_queries, tgt_test_docs, test_qrels, k=10)
    n_test_queries = test_qrels["query_row"].nunique()
    print(f"  native ceiling: recall={recall_native:.5f} ndcg={ndcg_native:.5f} ({n_test_queries} queries, {len(test_idx)} test docs)")

    results = []
    for train_size in sorted(train_sizes):
        train_idx = perm[:train_size]

        n_val = int(train_size * val_frac)
        n_fit = train_size - n_val
        fit_idx = train_idx[:n_fit]
        val_idx = train_idx[n_fit:]

        src_train_all = np.concatenate([src_docs[train_idx], src_queries], axis=0)
        tgt_train_all = np.concatenate([tgt_docs[train_idx], tgt_queries], axis=0)
        src_fit = np.concatenate([src_docs[fit_idx], src_queries], axis=0)
        tgt_fit = np.concatenate([tgt_docs[fit_idx], tgt_queries], axis=0)
        src_val = src_docs[val_idx]
        tgt_val = tgt_docs[val_idx]

        for method in methods:
            t0 = time.time()
            if method == "procrustes":
                M, method_label = fit_procrustes(src_train_all, tgt_train_all, src_dim, tgt_dim)
            elif method == "ridge":
                M, best_alpha, _ = fit_ridge(src_fit, tgt_fit, src_val, tgt_val)
                method_label = f"ridge(α={best_alpha})"
            else:
                raise ValueError(f"Unknown method: {method}")
            fit_time = time.time() - t0

            translated_queries = normalize(src_queries @ M)
            recall_trans, ndcg_trans = eval_metrics(translated_queries, tgt_test_docs, test_qrels, k=10)
            ratio = recall_trans / recall_native if recall_native > 0 else 0.0
            ndcg_ratio = ndcg_trans / ndcg_native if ndcg_native > 0 else 0.0

            print(f"  n={train_size:>5}  {method:>10}  ratio={ratio:.5f}  ndcg_ratio={ndcg_ratio:.5f}  "
                  f"(trans={recall_trans:.5f}  native={recall_native:.5f})  {fit_time:.1f}s")

            results.append({
                "source": source,
                "target": target,
                "method": method,
                "method_label": method_label,
                "train_size": train_size,
                "src_dim": src_dim,
                "tgt_dim": tgt_dim,
                "recall@10_translated": round(recall_trans, 5),
                "recall@10_native_target": round(recall_native, 5),
                "ratio": round(ratio, 5),
                "ndcg@10_translated": round(ndcg_trans, 5),
                "ndcg@10_native_target": round(ndcg_native, 5),
                "ndcg_ratio": round(ndcg_ratio, 5),
                "fit_time_s": round(fit_time, 3),
                "seed": seed,
            })

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sizes", type=int, nargs="+", default=DEFAULT_TRAIN_SIZES)
    ap.add_argument("--pairs", type=str, nargs="+", default=None,
                    help="Pair aliases (e.g. bge-e5 e5-gte) or 'all' for all representative pairs")
    ap.add_argument("--methods", type=str, nargs="+", default=["procrustes", "ridge"])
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
        results = run_fewshot(src, tgt, args.train_sizes,
                              methods=args.methods, seed=args.seed)
        all_results.extend(results)

    out_json = results_dir / "results.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_json}")

    if all_results:
        out_csv = results_dir / "results.csv"
        keys = ["source", "target", "method", "train_size",
                "recall@10_translated", "recall@10_native_target", "ratio",
                "ndcg@10_translated", "ndcg@10_native_target", "ndcg_ratio",
                "fit_time_s"]
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_results)
        print(f"CSV saved to {out_csv}")


if __name__ == "__main__":
    main()
