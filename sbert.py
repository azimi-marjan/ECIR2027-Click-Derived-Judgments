from __future__ import annotations

import json


# =========================
# CONFIGURATION
# =========================

# The SAME jsonl you indexed for BM25 (one {"id":"DOCxxxxxxx","contents":"..."} per line)
COLLECTION_JSONL = "data/EF_System/pyserini_pub_title_abstract.jsonl"
QUERIES_PATH     = "data/EF_System/530queries.tsv"

# Output: a DOC-id TREC run, the input to document_based_method.py
OUTPUT_RUN = "data/EF_System/res.sbert.doc.txt"

MODEL_NAME = "multi-qa-mpnet-base-dot-v1"   # 512-token model; or "multi-qa-MiniLM-L6-cos-v1" (256, faster)
TOP_K      = 1000        # documents per query — match your BM25 depth
BATCH_SIZE = 64
RUN_TAG    = "SBERTDoc"

# --- long-document handling ---
# SBERT silently truncates past the model's limit. We split any document longer
# than MAX_TOKENS into overlapping chunks, encode every chunk, and reduce each
# document to ONE score per query so stage 2 (document_based_method.py) is
# unchanged.
MAX_TOKENS   = 512       # set to the model's max_seq_length (mpnet=512, MiniLM=256)
CHUNK_STRIDE = 64        # token overlap between consecutive chunks
CHUNK_AGG    = "maxp"    # "maxp" = a doc's score is its best-matching chunk (recommended)
                         # "meanp" = average the chunk vectors into one doc vector


def chunk_by_tokens(tokenizer, text, max_tokens, stride):
    """Split text into overlapping token windows; return list of strings.
    Most documents fit in one window and pass through unchanged."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return [text]
    # leave room for the model's special tokens
    window = max_tokens - 2
    step = max(1, window - stride)
    chunks = []
    for start in range(0, len(ids), step):
        piece = ids[start:start + window]
        if not piece:
            break
        chunks.append(tokenizer.decode(piece))
        if start + window >= len(ids):
            break
    return chunks


def load_collection(path: str):
    """Yield (doc_id, contents) from the Pyserini jsonl."""
    ids, texts = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids.append(obj["id"])
            texts.append(obj.get("contents", ""))
    return ids, texts


def load_queries(path: str):
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                queries.append((parts[0].strip(), parts[1].strip()))
    return queries


def main():
    print("Loading collection (same jsonl BM25 indexed)...")
    doc_ids, doc_texts = load_collection(COLLECTION_JSONL)
    print(f"  {len(doc_ids):,} documents")

    queries = load_queries(QUERIES_PATH)
    qids = [q for q, _ in queries]
    print(f"  {len(queries):,} queries")

    import torch
    import transformers
    transformers.logging.set_verbosity_error()   # silence the 26k "longer than 512" warnings
    from sentence_transformers import SentenceTransformer, util
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\nLoading {MODEL_NAME} on {device} ...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_TOKENS
    tokenizer = model.tokenizer

    # Build chunks. chunk_owner[j] = index of the document chunk j belongs to.
    print(f"Chunking documents over {MAX_TOKENS} tokens ({CHUNK_AGG})...")
    chunk_texts, chunk_owner = [], []
    n_long = 0
    for di, text in enumerate(doc_texts):
        pieces = chunk_by_tokens(tokenizer, text, MAX_TOKENS, CHUNK_STRIDE)
        if len(pieces) > 1:
            n_long += 1
        for p in pieces:
            chunk_texts.append(p)
            chunk_owner.append(di)
    pct = 100 * n_long / max(1, len(doc_texts))
    print(f"  {n_long:,} documents were long enough to split "
          f"({pct:.1f}% of {len(doc_texts):,}; {len(chunk_texts):,} chunks total)")

    print("Encoding chunks (slow part, happens once)...")
    if CHUNK_AGG == "meanp":
        # average each document's chunk vectors into ONE document vector
        import numpy as np
        C = model.encode(chunk_texts, batch_size=BATCH_SIZE, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=True)
        D = np.zeros((len(doc_texts), C.shape[1]), dtype=C.dtype)
        counts = np.zeros(len(doc_texts), dtype=np.int64)
        for j, owner in enumerate(chunk_owner):
            D[owner] += C[j]; counts[owner] += 1
        D /= np.maximum(counts, 1)[:, None]
        D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        search_emb, owner_of = D, None
    else:  # "maxp": keep chunks separate, max over a doc's chunks after search
        search_emb = model.encode(chunk_texts, batch_size=BATCH_SIZE, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=True)
        owner_of = chunk_owner

    print("Encoding queries...")
    Q = model.encode([t for _, t in queries], batch_size=BATCH_SIZE,
                     convert_to_numpy=True, normalize_embeddings=True,
                     show_progress_bar=True)

    print(f"\nSearching top-{TOP_K} documents per query...")
    if owner_of is None:
        # one vector per document already
        hits = util.semantic_search(Q, search_emb, top_k=TOP_K)
        per_query = [[(doc_ids[h["corpus_id"]], float(h["score"])) for h in qh] for qh in hits]
    else:
        # search over chunks, then reduce to best chunk per document (MaxP)
        raw = util.semantic_search(Q, search_emb, top_k=max(TOP_K * 4, 4000))
        per_query = []
        for qh in raw:
            best = {}
            for h in qh:
                d = owner_of[h["corpus_id"]]; s = float(h["score"])
                if d not in best or s > best[d]:
                    best[d] = s
            ranked = sorted(best.items(), key=lambda x: -x[1])[:TOP_K]
            per_query.append([(doc_ids[d], s) for d, s in ranked])

    print(f"Writing DOC-id run -> {OUTPUT_RUN}")
    with open(OUTPUT_RUN, "w", encoding="utf-8") as f:
        for i, ranked in enumerate(per_query):
            qid = qids[i]
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {RUN_TAG}\n")

    print("\nDone. Next, aggregate to experts with your existing stage 2:")
    print("  In document_based_method.py set:")
    print(f"    BM25_RESULTS_PATH = \"{OUTPUT_RUN}\"")
    print("  then run it (try aggregation = 'sum', 'max', 'phi').")


if __name__ == "__main__":
    main()