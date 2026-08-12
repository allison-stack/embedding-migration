"""
translate.py

Ridge regression (and later MLP/contrastive) translators.
Compares against Procrustes baseline from procrustes.py.

Reuses the same data loading, train/test split, and recall@10 eval
so results are directly comparable.

Usage:
    # Single pair, ridge
    python translate.py --method ridge --source intfloat/e5-base-v2 --target Alibaba-NLP/gte-base-en-v1.5

    # All pairs, ridge
    python translate.py --method ridge --all-pairs

    # All pairs, all methods (for comparison table)
    python translate.py --method all --all-pairs

    # Specify data dirs (1M embeddings)
    python translate.py --method ridge --all-pairs \
        --emb-dir /workspace/data/embeddings_1m \
        --corpus-dir /workspace/data/corpus_1m
"""

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

# Lazy torch import — only needed for MLP method
torch = None
def _ensure_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch

# ── Defaults (same as procrustes.py after Day 5 edits) ──────────────────────
EMBED_DIR = Path("/workspace/data/embeddings_1m")
CORPUS_DIR = Path("/workspace/data/corpus_1m")
RESULTS_DIR = Path("/workspace/data/translate_results")

MODELS = [
    "intfloat/e5-base-v2",
    "BAAI/bge-base-en-v1.5",
    "Alibaba-NLP/gte-base-en-v1.5",
    "nomic-ai/nomic-embed-text-v1.5",
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-4B",
]

RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


# ── Helpers (same as procrustes.py) ──────────────────────────────────────────

def model_slug(name: str) -> str:
    return name.replace("/", "_")


def load_embeddings(model_name: str, split: str) -> np.ndarray:
    """Load all shards for a model/split, cast to float32."""
    slug = model_slug(model_name)
    d = EMBED_DIR / slug
    shards = sorted(d.glob(f"{split}_shard_*.npy"))
    if not shards:
        raise FileNotFoundError(f"No shards for {slug}/{split}")
    arrs = [np.load(s).astype(np.float32) for s in shards]
    return np.concatenate(arrs, axis=0)


def recall_at_k(query_emb, doc_emb, qrels_df, k=10):
    """Brute-force cosine recall@k (embeddings assumed L2-normalized)."""
    scores = query_emb @ doc_emb.T
    hits = 0
    total = 0
    for _, row in qrels_df.iterrows():
        qi = int(row["query_row"])
        di = int(row["corpus_row"])
        top_k = np.argsort(scores[qi])[::-1][:k]
        if di in top_k:
            hits += 1
        total += 1
    return hits / total if total > 0 else 0.0


def normalize(X):
    """L2-normalize rows."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.clip(norms, 1e-8, None)


# ── Translation methods ─────────────────────────────────────────────────────

def orthogonal_procrustes(A, B):
    """Orthogonal Procrustes (same dim only). Baseline from procrustes.py."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    return U @ Vt


def least_squares(A, B):
    """Unconstrained least squares (any dim). Baseline from procrustes.py."""
    M, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    return M


def fit_procrustes(src_train, tgt_train, src_dim, tgt_dim):
    """Fit Procrustes or least-squares depending on dim match."""
    if src_dim == tgt_dim:
        M = orthogonal_procrustes(src_train, tgt_train)
        method_name = "orthogonal_procrustes"
    else:
        M = least_squares(src_train, tgt_train)
        method_name = "least_squares"
    return M, method_name


def fit_ridge(src_train, tgt_train, src_val, tgt_val):
    """
    Fit Ridge regression with alpha selected on validation set.
    Returns (weight_matrix, best_alpha, val_scores_dict).
    """
    best_alpha = None
    best_score = -1.0
    val_scores = {}

    for alpha in RIDGE_ALPHAS:
        ridge = Ridge(alpha=alpha, fit_intercept=False)
        ridge.fit(src_train, tgt_train)
        # Evaluate on val: mean cosine similarity between translated and target
        translated_val = src_val @ ridge.coef_.T
        translated_val = normalize(translated_val)
        tgt_val_norm = normalize(tgt_val)
        # Mean cosine sim (row-wise dot product since both L2-normed)
        cos_sims = np.sum(translated_val * tgt_val_norm, axis=1)
        mean_cos = float(np.mean(cos_sims))
        val_scores[alpha] = mean_cos

        if mean_cos > best_score:
            best_score = mean_cos
            best_alpha = alpha

    # Refit on train+val combined with best alpha
    src_full = np.concatenate([src_train, src_val], axis=0)
    tgt_full = np.concatenate([tgt_train, tgt_val], axis=0)
    ridge = Ridge(alpha=best_alpha, fit_intercept=False)
    ridge.fit(src_full, tgt_full)
    M = ridge.coef_.T  # sklearn stores (n_targets, n_features), we want (src_dim, tgt_dim)

    return M, best_alpha, val_scores


# ── MLP with contrastive loss ────────────────────────────────────────────────

def infonce_loss(translated, targets, temperature=0.05):
    """
    InfoNCE contrastive loss. Each row i's positive is targets[i];
    all other rows in the batch are negatives.
    """
    translated = torch.nn.functional.normalize(translated, dim=1)
    targets = torch.nn.functional.normalize(targets, dim=1)
    logits = translated @ targets.T / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def fit_mlp(src_fit, tgt_fit, src_val, tgt_val, src_dim, tgt_dim,
            hidden_dim=1024, epochs=20, batch_size=1024, lr=1e-3,
            temperature=0.05, patience=3, device=None):
    """
    Train a 2-layer MLP with InfoNCE loss. Early-stops on val loss.
    Returns (weight_fn, info_dict) where weight_fn maps numpy arrays.
    """
    _ensure_torch()

    class TranslatorMLP(torch.nn.Module):
        """2-layer MLP: src_dim → hidden → tgt_dim."""
        def __init__(self, src_dim, tgt_dim, hidden_dim=1024, dropout=0.1):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(src_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(hidden_dim, tgt_dim),
            )

        def forward(self, x):
            return self.net(x)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = TranslatorMLP(src_dim, tgt_dim, hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Convert to tensors
    src_fit_t = torch.from_numpy(src_fit).to(device)
    tgt_fit_t = torch.from_numpy(tgt_fit).to(device)
    src_val_t = torch.from_numpy(src_val).to(device)
    tgt_val_t = torch.from_numpy(tgt_val).to(device)

    n = src_fit_t.shape[0]
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = []

    for epoch in range(epochs):
        model.train()
        # Shuffle
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 32:  # skip tiny tail batches (bad for contrastive)
                continue
            src_batch = src_fit_t[idx]
            tgt_batch = tgt_fit_t[idx]

            translated = model(src_batch)
            loss = infonce_loss(translated, tgt_batch, temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)

        # Val loss
        model.eval()
        with torch.no_grad():
            val_translated = model(src_val_t)
            val_loss = infonce_loss(val_translated, tgt_val_t, temperature).item()

        history.append({"epoch": epoch + 1, "train_loss": avg_train_loss, "val_loss": val_loss})
        print(f"    epoch {epoch+1:>2}/{epochs}: train_loss={avg_train_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"    early stop at epoch {epoch+1}")
                break

    # Load best checkpoint
    model.load_state_dict(best_state)
    model.eval()

    # Return a numpy-compatible translate function
    def translate_fn(X_np):
        with torch.no_grad():
            X_t = torch.from_numpy(X_np).to(device)
            out = model(X_t).cpu().numpy()
        return out

    info = {
        "best_val_loss": best_val_loss,
        "epochs_trained": len(history),
        "hidden_dim": hidden_dim,
        "lr": lr,
        "batch_size": batch_size,
        "temperature": temperature,
        "device": device,
    }
    return translate_fn, info


# ── Main evaluation loop ────────────────────────────────────────────────────

def run_pair(source, target, method, train_size=5000, val_frac=0.2, seed=42):
    """
    Run one source→target translation with the specified method.
    Uses the same train/test split logic as procrustes.py, but adds
    a validation split carved from the training set for hyperparameter
    selection (ridge).
    """
    print(f"\n{'='*60}")
    print(f"  {method}: {source} → {target}")
    print(f"{'='*60}")

    # Load embeddings
    src_docs = load_embeddings(source, "corpus")
    src_queries = load_embeddings(source, "queries")
    tgt_docs = load_embeddings(target, "corpus")
    tgt_queries = load_embeddings(target, "queries")

    n_docs = src_docs.shape[0]
    src_dim = src_docs.shape[1]
    tgt_dim = tgt_docs.shape[1]

    assert src_docs.shape[0] == tgt_docs.shape[0], "doc count mismatch"
    assert src_queries.shape[0] == tgt_queries.shape[0], "query count mismatch"

    qrels_df = pd.read_parquet(CORPUS_DIR / "qrels.parquet")

    # Train/test split on corpus indices — SAME seed & logic as procrustes.py
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_docs)
    train_idx = perm[:train_size]
    test_idx = perm[train_size:]

    # Sub-split training into train/val for methods that need it
    n_train = len(train_idx)
    n_val = int(n_train * val_frac)
    n_fit = n_train - n_val
    fit_idx = train_idx[:n_fit]
    val_idx = train_idx[n_fit:]

    print(f"  dims: {src_dim} → {tgt_dim}")
    print(f"  fit: {n_fit}, val: {n_val}, test: {len(test_idx)}")

    # Build training data: stack docs + queries (Day 4 fix for prefix asymmetry)
    src_fit = np.concatenate([src_docs[fit_idx], src_queries], axis=0)
    tgt_fit = np.concatenate([tgt_docs[fit_idx], tgt_queries], axis=0)
    src_val = np.concatenate([src_docs[val_idx]], axis=0)
    tgt_val = np.concatenate([tgt_docs[val_idx]], axis=0)

    # For Procrustes refit (uses all train data, no val needed)
    src_train_all = np.concatenate([src_docs[train_idx], src_queries], axis=0)
    tgt_train_all = np.concatenate([tgt_docs[train_idx], tgt_queries], axis=0)

    # ── Fit ──
    extra_info = {}
    t0 = time.time()

    if method == "procrustes":
        M, method_label = fit_procrustes(src_train_all, tgt_train_all, src_dim, tgt_dim)

    elif method == "ridge":
        M, best_alpha, val_scores = fit_ridge(src_fit, tgt_fit, src_val, tgt_val)
        method_label = f"ridge(α={best_alpha})"
        extra_info["best_alpha"] = best_alpha
        extra_info["val_scores"] = {str(k): v for k, v in val_scores.items()}
        print(f"  alpha sweep: {', '.join(f'{a}={s:.4f}' for a, s in val_scores.items())}")
        print(f"  best alpha: {best_alpha}")

    elif method == "mlp":
        _ensure_torch()
        translate_fn, mlp_info = fit_mlp(
            src_fit, tgt_fit, src_val, tgt_val, src_dim, tgt_dim,
            hidden_dim=1024, epochs=20, batch_size=1024, lr=1e-3,
            temperature=0.05, patience=3,
        )
        method_label = "mlp_contrastive"
        extra_info["mlp"] = mlp_info
        M = None  # signal to use translate_fn instead

    else:
        raise ValueError(f"Unknown method: {method}")

    fit_time = time.time() - t0
    print(f"  method: {method_label}, fit in {fit_time:.3f}s")

    # ── Translate & evaluate ──
    if M is not None:
        translated_queries = normalize(src_queries @ M)
    else:
        translated_queries = normalize(translate_fn(src_queries))

    # Filter qrels to test set
    test_set = set(test_idx.tolist())
    test_qrels = qrels_df[qrels_df["corpus_row"].isin(test_set)].copy()
    test_idx_list = test_idx.tolist()
    old_to_new = {old: new for new, old in enumerate(test_idx_list)}
    test_qrels["corpus_row"] = test_qrels["corpus_row"].map(old_to_new)
    test_qrels = test_qrels.dropna(subset=["corpus_row"])
    test_qrels["corpus_row"] = test_qrels["corpus_row"].astype(int)

    n_test_queries = test_qrels["query_row"].nunique()
    print(f"  test qrels: {len(test_qrels)} pairs, {n_test_queries} unique queries")

    if len(test_qrels) == 0:
        print("  SKIP — no qrels in test split")
        return None

    tgt_test_docs = tgt_docs[test_idx]

    recall_trans = recall_at_k(translated_queries, tgt_test_docs, test_qrels, k=10)

    # Native ceiling: target queries against target test docs
    recall_native = recall_at_k(tgt_queries, tgt_test_docs, test_qrels, k=10)

    ratio = recall_trans / recall_native if recall_native > 0 else 0.0

    print(f"  recall@10: translated={recall_trans:.5f}  native={recall_native:.5f}  ratio={ratio:.5f}")

    result = {
        "source": source,
        "target": target,
        "method": method,
        "method_label": method_label,
        "src_dim": src_dim,
        "tgt_dim": tgt_dim,
        "train_size": train_size,
        "fit_time_s": round(fit_time, 3),
        "recall@10_translated": round(recall_trans, 5),
        "recall@10_native_target": round(recall_native, 5),
        "ratio": round(ratio, 5),
        **extra_info,
    }
    return result


def main():
    ap = argparse.ArgumentParser(description="Embedding translation: ridge and baselines")
    ap.add_argument("--method", type=str, default="ridge",
                    choices=["procrustes", "ridge", "mlp", "all"],
                    help="Translation method (or 'all' to run all methods)")
    ap.add_argument("--source", type=str, help="Source model name")
    ap.add_argument("--target", type=str, help="Target model name")
    ap.add_argument("--all-pairs", action="store_true",
                    help="Run all ordered pairs of models")
    ap.add_argument("--train-size", type=int, default=5000)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--emb-dir", type=str, default=None)
    ap.add_argument("--corpus-dir", type=str, default=None)
    ap.add_argument("--results-dir", type=str, default=None)
    args = ap.parse_args()

    global EMBED_DIR, CORPUS_DIR, RESULTS_DIR
    if args.emb_dir:
        EMBED_DIR = Path(args.emb_dir)
    if args.corpus_dir:
        CORPUS_DIR = Path(args.corpus_dir)
    if args.results_dir:
        RESULTS_DIR = Path(args.results_dir)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Build pair list
    if args.all_pairs:
        pairs = list(itertools.permutations(MODELS, 2))
    elif args.source and args.target:
        pairs = [(args.source, args.target)]
    else:
        # Default: the interesting pair
        pairs = [("intfloat/e5-base-v2", "Alibaba-NLP/gte-base-en-v1.5")]

    # Build method list
    if args.method == "all":
        methods = ["procrustes", "ridge", "mlp"]
    else:
        methods = [args.method]

    all_results = []
    for method in methods:
        for src, tgt in pairs:
            result = run_pair(src, tgt, method,
                              train_size=args.train_size,
                              val_frac=args.val_frac,
                              seed=args.seed)
            if result:
                all_results.append(result)

    # Save JSON
    out_json = RESULTS_DIR / "results.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_json}")

    # Save CSV (for easy plotting later)
    if all_results:
        out_csv = RESULTS_DIR / "results.csv"
        keys = ["method", "source", "target", "src_dim", "tgt_dim",
                "recall@10_translated", "recall@10_native_target", "ratio",
                "fit_time_s", "train_size"]
        # Only include keys that exist in results
        keys = [k for k in keys if k in all_results[0]]
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_results)
        print(f"CSV saved to {out_csv}")

    # Summary table
    print(f"\n{'='*90}")
    print(f"{'Method':>12} {'Source':>18} {'Target':>18} {'Trans':>8} {'Native':>8} {'Ratio':>8} {'Time':>6}")
    print(f"{'-'*90}")
    for r in all_results:
        src_short = r['source'].split('/')[-1][:16]
        tgt_short = r['target'].split('/')[-1][:16]
        print(f"{r['method']:>12} {src_short:>18} {tgt_short:>18} "
              f"{r['recall@10_translated']:>8.5f} "
              f"{r['recall@10_native_target']:>8.5f} "
              f"{r['ratio']:>8.5f} "
              f"{r['fit_time_s']:>5.1f}s")

    print(f"\n{'='*90}")


if __name__ == "__main__":
    main()
