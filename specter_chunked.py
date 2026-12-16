from __future__ import annotations

import json
import numpy as np


# =========================
# CONFIGURATION
# =========================

COLLECTION_JSONL = "data/EF_System/pyserini_pub_title_abstract.jsonl"
QUERIES_PATH     = "data/EF_System/530queries.tsv"
OUTPUT_RUN       = "data/EF_System/res.specter_chunked.doc.txt"

BASE_MODEL      = "allenai/specter2_base"
DOC_ADAPTER     = "allenai/specter2"              # proximity adapter (paper retrieval)
QUERY_ADAPTER   = "allenai/specter2_adhoc_query"  # short-query adapter

TOP_K        = 1000        # documents per query — match your BM25 depth
BATCH_SIZE   = 32
MAX_TOKENS   = 512
CHUNK_STRIDE = 64          # token overlap between consecutive windows (same as mpnet script)
RUN_TAG      = "SPECTER2Doc"


def chunk_by_tokens(tokenizer, text: str, max_tokens: int, stride: int):
    """Split text into overlapping token windows using the HuggingFace tokenizer API.
    Returns a list of decoded strings. Most documents return a list of length 1."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return [text]
    window = max_tokens - 2        # leave room for [CLS] and [SEP]
    step   = max(1, window - stride)
    chunks = []
    for start in range(0, len(ids), step):
        piece = ids[start:start + window]
        if not piece:
            break
        chunks.append(tokenizer.decode(piece, skip_special_tokens=True))
        if start + window >= len(ids):
            break
    return chunks


def load_collection(path: str):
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


def encode_cls(model, tokenizer, texts, device, batch_size,
               normalize=True, chunk=True):
    """
    Encode a list of strings with CLS pooling (SPECTER2 convention).

    Long-document handling (MaxP, identical to the mpnet script):
      - texts <= MAX_TOKENS  : encoded as-is (the 94.4% majority)
      - texts >  MAX_TOKENS  : split into overlapping 512-token windows;
                               each window is encoded and the document vector
                               is taken from its best-matching chunk at
                               SEARCH time (chunk embeddings kept separate;
                               MaxP reduction happens in main()).

    Returns (embeddings, chunk_owner) where:
      embeddings  : (N_chunks, dim) float32 array, normalized if normalize=True
      chunk_owner : list of length N_chunks mapping each chunk row -> doc index
                    (all same index if no chunking occurred for that doc)
    """
    import torch

    # --- build flat chunk list, recording which doc each chunk belongs to ---
    if chunk:
        chunk_texts, chunk_owner = [], []
        n_long = 0
        for di, text in enumerate(texts):
            pieces = chunk_by_tokens(tokenizer, text, MAX_TOKENS, CHUNK_STRIDE)
            if len(pieces) > 1:
                n_long += 1
            for p in pieces:
                chunk_texts.append(p)
                chunk_owner.append(di)
        if n_long:
            pct = 100 * n_long / max(1, len(texts))
            print(f"    {n_long:,} documents split into chunks "
                  f"({pct:.1f}% of {len(texts):,}; "
                  f"{len(chunk_texts):,} chunks total)")
    else:
        chunk_texts = texts
        chunk_owner = list(range(len(texts)))

    # --- encode all chunks in batches ---
    out = []
    model.eval()
    model_device = next(model.parameters()).device
    with torch.no_grad():
        for start in range(0, len(chunk_texts), batch_size):
            batch = chunk_texts[start:start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=MAX_TOKENS, return_tensors="pt")
            enc = {k: v.to(model_device) for k, v in enc.items()}
            res = model(**enc)
            hidden = getattr(res, "last_hidden_state", None)
            if hidden is None:
                hidden = res[0]
            emb = hidden[:, 0, :].cpu().numpy().astype("float32")
            out.append(emb)
            done = min(start + batch_size, len(chunk_texts))
            if done % (batch_size * 50) == 0 or done == len(chunk_texts):
                print(f"    encoded {done:,}/{len(chunk_texts):,} chunks")

    M = np.vstack(out)
    if normalize:
        M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return M, chunk_owner


def main():
    print("Loading collection (same jsonl BM25 indexed)...")
    doc_ids, doc_texts = load_collection(COLLECTION_JSONL)
    print(f"  {len(doc_ids):,} documents")

    queries = load_queries(QUERIES_PATH)
    qids = [q for q, _ in queries]
    query_texts = [t for _, t in queries]
    print(f"  {len(queries):,} queries")

    import torch
    import transformers
    transformers.logging.set_verbosity_error()
    from transformers import AutoTokenizer
    from adapters import AutoAdapterModel

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\nLoading {BASE_MODEL} (adapters load on CPU first) ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoAdapterModel.from_pretrained(BASE_MODEL)   # stays on CPU for now

    # Load BOTH adapters while the model is still on CPU, so their weights are
    # created on the same device as the base, then we move everything together.
    print(f"Loading adapters: {DOC_ADAPTER}  and  {QUERY_ADAPTER}")
    model.load_adapter(DOC_ADAPTER, source="hf", load_as="proximity")
    model.load_adapter(QUERY_ADAPTER, source="hf", load_as="adhoc_query")

    # ---- DOCUMENTS: proximity adapter ----
    model.set_active_adapters("proximity")
    model.to(device)
    print(f"\nActive adapter: proximity (documents) on {device}")
    print("Encoding documents (MaxP chunking for docs > 512 tokens)...")
    D, chunk_owner = encode_cls(model, tokenizer, doc_texts, device, BATCH_SIZE)

    # ---- QUERIES: ad-hoc query adapter ----
    model.set_active_adapters("adhoc_query")
    model.to(device)
    print(f"\nActive adapter: adhoc_query (queries) on {device}")
    print("Encoding queries (no chunking — queries are short)...")
    Q, _ = encode_cls(model, tokenizer, query_texts, device, BATCH_SIZE, chunk=False)

    # ---- search: dot product over chunks, MaxP reduce to one score per doc ----
    print(f"\nSearching top-{TOP_K} documents per query (MaxP over chunks)...")
    per_query = []
    Dt = D.T   # (dim, N_chunks)
    for i in range(len(qids)):
        sims = Q[i] @ Dt                          # (N_chunks,)
        # MaxP: keep best chunk score per document
        best = {}
        for chunk_idx, score in enumerate(sims):
            doc_idx = chunk_owner[chunk_idx]
            s = float(score)
            if doc_idx not in best or s > best[doc_idx]:
                best[doc_idx] = s
        # sort by score, keep top-k
        ranked = sorted(best.items(), key=lambda x: -x[1])[:TOP_K]
        per_query.append([(doc_ids[d], s) for d, s in ranked])
        if (i + 1) % 100 == 0 or (i + 1) == len(qids):
            print(f"    searched {i+1:,}/{len(qids):,} queries")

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