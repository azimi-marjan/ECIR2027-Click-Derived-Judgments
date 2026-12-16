from __future__ import annotations

import json
import numpy as np


# =========================
# CONFIGURATION
# =========================

COLLECTION_JSONL = "data/EF_System/pyserini_pub_title_abstract.jsonl"
QUERIES_PATH     = "data/EF_System/530queries.tsv"
OUTPUT_RUN       = "data/EF_System/res.specter_truncated.doc.txt"

BASE_MODEL      = "allenai/specter2_base"
DOC_ADAPTER     = "allenai/specter2"              # proximity adapter (paper retrieval)
QUERY_ADAPTER   = "allenai/specter2_adhoc_query"  # short-query adapter

TOP_K      = 1000        # documents per query — match your BM25 depth
BATCH_SIZE = 32
MAX_TOKENS = 512
RUN_TAG    = "SPECTER2Doc"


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


def encode_cls(model, tokenizer, texts, device, batch_size, normalize=True):
    """Encode a list of strings; pool the CLS token (first token of last hidden
    state), exactly as SPECTER2 expects. Returns an (N, dim) float32 array."""
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=MAX_TOKENS, return_tensors="pt").to(device)
            res = model(**enc)
            # CLS = first token of the last hidden state
            emb = res.last_hidden_state[:, 0, :]
            emb = emb.cpu().numpy().astype("float32")
            out.append(emb)
            done = min(start + batch_size, len(texts))
            if done % (batch_size * 50) == 0 or done == len(texts):
                print(f"    encoded {done:,}/{len(texts):,}")
    M = np.vstack(out)
    if normalize:
        M /= (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return M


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
    print(f"\nLoading {BASE_MODEL} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoAdapterModel.from_pretrained(BASE_MODEL).to(device)

    # ---- DOCUMENTS: proximity adapter ----
    print(f"Activating document adapter: {DOC_ADAPTER}")
    doc_adapter_name = model.load_adapter(DOC_ADAPTER, source="hf", set_active=True)
    print("Encoding documents (proximity adapter, truncated at 512)...")
    D = encode_cls(model, tokenizer, doc_texts, device, BATCH_SIZE)

    # ---- QUERIES: ad-hoc query adapter ----
    print(f"\nActivating query adapter: {QUERY_ADAPTER}")
    # deactivate the doc adapter, load+activate the query adapter
    try:
        model.set_active_adapters(None)
    except Exception:
        pass
    query_adapter_name = model.load_adapter(QUERY_ADAPTER, source="hf", set_active=True)
    print("Encoding queries (adhoc_query adapter)...")
    Q = encode_cls(model, tokenizer, query_texts, device, BATCH_SIZE)

    # ---- search: dot product (vectors normalized -> cosine) ----
    print(f"\nSearching top-{TOP_K} documents per query...")
    # chunked matmul to stay memory-safe over ~474k docs
    per_query = []
    Dt = D.T  # (dim, N)
    for i in range(len(qids)):
        sims = Q[i] @ Dt                      # (N,)
        if TOP_K < sims.shape[0]:
            idx = np.argpartition(-sims, TOP_K)[:TOP_K]
            idx = idx[np.argsort(-sims[idx])]
        else:
            idx = np.argsort(-sims)
        per_query.append([(doc_ids[j], float(sims[j])) for j in idx])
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