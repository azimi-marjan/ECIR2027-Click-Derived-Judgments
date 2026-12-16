from __future__ import annotations

import json
import os

# =========================
# CONFIGURATION
# =========================

COLLECTION_JSONL = "data/EF_System/pyserini_pub_title_abstract.jsonl"
QUERIES_PATH = "data/EF_System/530queries.tsv"
OUTPUT_RUN = "data/EF_System/res.colbertv2.doc.512.txt"

EXPERIMENT_ROOT = "data/EF_System/colbert_experiments"
INDEX_NAME = "fae_pubs.colbertv2.512"

CHECKPOINT   = "colbert-ir/colbertv2.0"
DOC_MAXLEN   = 512      # truncation length; matches the mpnet window size
QUERY_MAXLEN = 32       # FaE queries average 2.0 terms; 32 is generous
NBITS        = 2        # PLAID residual compression (2 is the standard setting)
TOP_K        = 1000     # documents per query -- match BM25 depth
RUN_TAG      = "ColBERTDoc"
DO_INDEX     = True     # set False after the index is built once


def load_collection(path):
    ids, texts = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids.append(obj["id"])
            # ColBERT dislikes newlines/tabs inside a passage
            ids and texts.append(" ".join(obj.get("contents", "").split()))
    return ids, texts


def load_queries(path):
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                queries.append((parts[0].strip(), parts[1].strip()))
    return queries


def main():
    from colbert import Indexer, Searcher
    from colbert.infra import Run, RunConfig, ColBERTConfig

    print("Loading collection (same jsonl BM25 indexed)...")
    doc_ids, doc_texts = load_collection(COLLECTION_JSONL)
    print(f"  {len(doc_ids):,} documents")

    queries = load_queries(QUERIES_PATH)
    print(f"  {len(queries):,} queries")

    # ColBERT addresses passages by integer position; doc_ids[pid] maps back.
    os.makedirs(EXPERIMENT_ROOT, exist_ok=True)

    with Run().context(RunConfig(nranks=1, experiment="fae",
                                 root=EXPERIMENT_ROOT)):
        config = ColBERTConfig(
            doc_maxlen=DOC_MAXLEN,
            query_maxlen=QUERY_MAXLEN,
            nbits=NBITS,
        )

        if DO_INDEX:
            print(f"\nIndexing {len(doc_texts):,} documents with PLAID "
                  f"(one-off; hours on GPU)...")
            indexer = Indexer(checkpoint=CHECKPOINT, config=config)
            indexer.index(name=INDEX_NAME, collection=doc_texts, overwrite=True)

        print("\nLoading searcher...")
        searcher = Searcher(index=INDEX_NAME, collection=doc_texts,
                            config=config)

        print(f"Searching top-{TOP_K} documents per query...")
        with open(OUTPUT_RUN, "w", encoding="utf-8") as f:
            for i, (qid, qtext) in enumerate(queries, 1):
                pids, ranks, scores = searcher.search(qtext, k=TOP_K)
                for pid, rank, score in zip(pids, ranks, scores):
                    f.write(f"{qid} Q0 {doc_ids[pid]} {rank} "
                            f"{score:.6f} {RUN_TAG}\n")
                if i % 50 == 0 or i == len(queries):
                    print(f"    {i}/{len(queries)} queries")

    print(f"\nWrote {OUTPUT_RUN}")
    print("Next: document_based_method.py with")
    print(f"  BM25_RESULTS_PATH = \"{OUTPUT_RUN}\"")
    print("  aggregation = 'sum'   (RQ1 keeps aggregation FIXED at sum)")


if __name__ == "__main__":
    main()