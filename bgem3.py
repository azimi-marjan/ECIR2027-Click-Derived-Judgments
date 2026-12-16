from __future__ import annotations

import json

# =========================
# CONFIGURATION
# =========================

COLLECTION_JSONL = "data/EF_System/pyserini_pub_title_abstract.jsonl"
QUERIES_PATH     = "data/EF_System/530queries.tsv"
OUTPUT_RUN       = "data/EF_System/res.bgem3.doc.txt"

MODEL_NAME = "BAAI/bge-m3"
TOP_K      = 1000       # documents per query -- match BM25 depth
BATCH_SIZE = 16         # 8192-token model is memory-hungry; lower if OOM
RUN_TAG    = "BGEM3Doc"

MAX_TOKENS   = 8192
CHUNK_STRIDE = 64
# with MAX_TOKENS=8192 chunking is a no-op for this collection; kept for safety


def chunk_by_tokens(tokenizer, text, max_tokens, stride):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return [text]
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


def load_collection(path):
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


def load_queries(path):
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
    transformers.logging.set_verbosity_error()
    from sentence_transformers import SentenceTransformer, util
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\nLoading {MODEL_NAME} on {device} ...")
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_TOKENS
    tokenizer = model.tokenizer

    print(f"Chunking documents over {MAX_TOKENS} tokens (rarely triggers)...")
    chunk_texts, chunk_owner = [], []
    n_long = 0
    for di, text in enumerate(doc_texts):
        pieces = chunk_by_tokens(tokenizer, text, MAX_TOKENS, CHUNK_STRIDE)
        if len(pieces) > 1:
            n_long += 1
        for p in pieces:
            chunk_texts.append(p)
            chunk_owner.append(di)
    print(f"  {n_long:,} documents split; {len(chunk_texts):,} units total")

    print("Encoding documents (slow part, happens once)...")
    search_emb = model.encode(chunk_texts, batch_size=BATCH_SIZE,
                              convert_to_numpy=True, normalize_embeddings=True,
                              show_progress_bar=True)

    print("Encoding queries...")
    Q = model.encode([t for _, t in queries], batch_size=BATCH_SIZE,
                     convert_to_numpy=True, normalize_embeddings=True,
                     show_progress_bar=True)

    print(f"\nSearching top-{TOP_K} documents per query...")
    if n_long == 0:
        hits = util.semantic_search(Q, search_emb, top_k=TOP_K)
        per_query = [[(doc_ids[h["corpus_id"]], float(h["score"])) for h in qh]
                     for qh in hits]
    else:
        raw = util.semantic_search(Q, search_emb, top_k=max(TOP_K * 4, 4000))
        per_query = []
        for qh in raw:
            best = {}
            for h in qh:
                d = chunk_owner[h["corpus_id"]]
                s = float(h["score"])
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

    print("\nDone. Next: document_based_method.py with")
    print(f"  BM25_RESULTS_PATH = \"{OUTPUT_RUN}\"")
    print("  aggregation = 'sum'   (RQ1 keeps aggregation FIXED at sum)")


if __name__ == "__main__":
    main()