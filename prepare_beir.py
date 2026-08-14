"""
prepare_beir.py

Converts downloaded BEIR datasets (SciFact, FiQA, NFCorpus) into the same
parquet + manifest format that embed.py expects.

For each dataset, produces:
    {out_dir}/corpus.parquet    — doc_id, text
    {out_dir}/queries.parquet   — query_id, text
    {out_dir}/manifest.json     — corpus_hash, queries_hash
    {out_dir}/qrels.parquet     — query_row, corpus_row (integer indices)

Usage:
    python prepare_beir.py                          # all three datasets
    python prepare_beir.py --datasets scifact fiqa  # specific datasets
    python prepare_beir.py --beir-dir /workspace/data/beir
"""

import argparse
import hashlib
import json
from pathlib import Path

import ftfy
import pandas as pd
from beir.datasets.data_loader import GenericDataLoader

BEIR_DIR = Path("/workspace/data/beir")
DATASETS = ["scifact", "fiqa", "nfcorpus"]


def id_hash(ids) -> str:
    """Order-sensitive fingerprint of an ID column. Same as prepare_corpus.py."""
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def prepare_one(dataset: str, beir_dir: Path):
    data_dir = beir_dir / dataset
    out_dir = data_dir  # write outputs alongside the raw BEIR files

    print(f"\n{'='*60}")
    print(f"  Preparing {dataset}")
    print(f"{'='*60}")

    # ── Load with BEIR ───────────────────────────────────────────────────
    corpus, queries, qrels = GenericDataLoader(str(data_dir)).load(split="test")

    # ── Corpus ───────────────────────────────────────────────────────────
    # corpus: {doc_id: {"title": ..., "text": ...}}
    doc_ids = sorted(corpus.keys())
    doc_id_to_row = {did: i for i, did in enumerate(doc_ids)}

    corpus_rows = []
    for did in doc_ids:
        entry = corpus[did]
        title = entry.get("title", "").strip()
        text = entry.get("text", "").strip()
        combined = f"{title} {text}".strip() if title else text
        combined = ftfy.fix_text(combined)
        corpus_rows.append({"doc_id": did, "text": combined})

    corpus_df = pd.DataFrame(corpus_rows)
    corpus_df.to_parquet(out_dir / "corpus.parquet", index=False)
    print(f"  corpus: {len(corpus_df):,} docs")

    # ── Queries ──────────────────────────────────────────────────────────
    query_ids = sorted(queries.keys())
    query_id_to_row = {qid: i for i, qid in enumerate(query_ids)}

    query_rows = []
    for qid in query_ids:
        text = ftfy.fix_text(queries[qid].strip())
        query_rows.append({"query_id": qid, "text": text})

    queries_df = pd.DataFrame(query_rows)
    queries_df.to_parquet(out_dir / "queries.parquet", index=False)
    print(f"  queries: {len(queries_df):,} queries")

    # ── Manifest ─────────────────────────────────────────────────────────
    manifest = {
        "dataset": dataset,
        "corpus_hash": id_hash(corpus_df["doc_id"]),
        "queries_hash": id_hash(queries_df["query_id"]),
        "n_docs": len(corpus_df),
        "n_queries": len(queries_df),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"  corpus_hash: {manifest['corpus_hash']}")
    print(f"  queries_hash: {manifest['queries_hash']}")

    # ── Qrels ────────────────────────────────────────────────────────────
    # qrels: {query_id: {doc_id: relevance_score}}
    # Keep only positive relevance (score > 0)
    qrel_rows = []
    skipped_q, skipped_d = 0, 0
    for qid, doc_scores in qrels.items():
        if qid not in query_id_to_row:
            skipped_q += 1
            continue
        for did, score in doc_scores.items():
            if score <= 0:
                continue
            if did not in doc_id_to_row:
                skipped_d += 1
                continue
            qrel_rows.append({
                "query_row": query_id_to_row[qid],
                "corpus_row": doc_id_to_row[did],
            })

    qrels_df = pd.DataFrame(qrel_rows)
    qrels_df.to_parquet(out_dir / "qrels.parquet", index=False)
    print(f"  qrels: {len(qrels_df):,} positive pairs")
    if skipped_q or skipped_d:
        print(f"  skipped: {skipped_q} unknown queries, {skipped_d} unknown docs")

    return manifest


def main():
    ap = argparse.ArgumentParser(description="Prepare BEIR datasets for embed.py")
    ap.add_argument("--datasets", nargs="+", default=DATASETS,
                    choices=DATASETS, help="Which datasets to prepare")
    ap.add_argument("--beir-dir", type=str, default=None)
    args = ap.parse_args()

    beir_dir = Path(args.beir_dir) if args.beir_dir else BEIR_DIR

    for ds in args.datasets:
        prepare_one(ds, beir_dir)

    print("\nDone. Next step: embed each dataset with embed.py")
    print("Example:")
    print(f"  python embed.py --model intfloat/e5-base-v2 \\")
    print(f"      --input {beir_dir}/scifact/corpus.parquet \\")
    print(f"      --output {beir_dir}/scifact/embeddings/intfloat_e5-base-v2 \\")
    print(f"      --prefix-type doc --batch-size 256")


if __name__ == "__main__":
    main()
