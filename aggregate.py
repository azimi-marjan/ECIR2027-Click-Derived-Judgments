from __future__ import annotations   # Python 3.8 compatibility

import os
import math
from collections import defaultdict


# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION  —  edit these paths, then run
# ════════════════════════════════════════════════════════════════════════════

QUERIES_PATH      = "data/EF_System/530queries.tsv"
TREC_CORPUS_PATH  = "data/EF_System/publications_information_trec.txt"
AUTHORS_TSV_PATH  = "data/EF_System/map_authorID_authorName.tsv"
BM25_RESULTS_PATH = "data/EF_System/res.colbertv2.doc.512.txt"




# ════════════════════════════════════════════════════════════════════════════



# Output files — automatically named from the input BM25 file
OUTPUT_ID_PATH = "data/EF_System/res.db.colbertv2.512.publications.both.titleabstract.txt"
OUTPUT_NAME_PATH = "data/EF_System/res.db.colbertv2.512.publications.both.titleabstract.readable.txt"

# ════════════════════════════════════════════════════════════════════════════


# ── data classes ─────────────────────────────────────────────────────────────

class Author:
    def __init__(self, author_id: str):
        self.id       = author_id   # formatted AUT0005633
        self.articles = []
        self.PEQ_D    = 0.0

    def add_article(self, article: Article):
        self.articles.append(article)

    def __repr__(self):
        return f"Author({self.id})"


class Article:
    def __init__(self, article_id: str):
        self.id      = article_id   # formatted DOC1961892
        self.authors = []
        self.pdqs    = defaultdict(float)   # query_id -> BM25 score
        self.ranks   = defaultdict(int)     # query_id -> rank
        self.year    = None

    def add_author(self, author: Author):
        self.authors.append(author)

    def __repr__(self):
        return f"Article({self.id})"


class Query:
    def __init__(self, query_id: str, query_text: str = ""):
        self.id           = query_id
        self.text         = query_text
        self.articles     = []
        self.authors      = []
        self.sorted_authors = []

    def sort_authors_peqd(self):
        """Sort authors by PEQ_D descending; break ties by id descending."""
        self.sorted_authors = sorted(
            self.authors,
            key=lambda x: (-x.PEQ_D, x.id),
            reverse=False
        )

    def __repr__(self):
        return f"Query({self.id}: {self.text[:30]!r})"


# ── id normalisation helpers ──────────────────────────────────────────────────
#
# The TREC corpus file stores ids as DOC1961892 / AUT0005633 (7-digit padded).
#
# The BM25 results file format depends on how the Pyserini index was built:
#   OLD (id without DOC prefix in jsonl): "1 Q0 1961892 1 6.148 Anserini"
#   NEW (id with DOC prefix in jsonl):    "1 Q0 DOC1961892 1 6.148 Anserini"
#
# raw_to_doc_id() handles BOTH formats so the code works regardless of
# which version of the index was used.

def raw_to_doc_id(raw: str) -> str:
    """
    Normalise a publication id from a BM25 results line to DOC format.

    Handles all three cases that can appear in the BM25 results file:
      "1961892"    -> "DOC1961892"   (raw numeric, old index format)
      "DOC1961892" -> "DOC1961892"   (already DOC-prefixed, new index format)
      "1271294.0"  -> "DOC1271294"   (float string from lenient parser)
    """
    raw = raw.strip()
    if raw.startswith("DOC"):
        # Already has DOC prefix — just ensure it is correctly zero-padded
        numeric = raw[3:]
        try:
            return f"DOC{int(float(numeric)):07d}"
        except (ValueError, TypeError):
            return raw
    else:
        # Raw numeric (possibly float string) — add DOC prefix + zero-pad
        try:
            return f"DOC{int(float(raw)):07d}"
        except (ValueError, TypeError):
            return raw


def raw_to_author_id(raw: str) -> str:
    """
    Convert a raw numeric expert id to the padded author id format.
    '5633'    -> 'AUT0005633'
    '1964389' -> 'AUT1964389'
    """
    raw = raw.strip()
    try:
        return f"AUT{int(raw):07d}"
    except ValueError:
        return raw


def doc_id_to_raw(doc_id: str) -> str:
    """Strip DOC prefix and leading zeros: 'DOC0585193' -> '585193'."""
    if doc_id.startswith("DOC"):
        return str(int(doc_id[3:]))
    return doc_id


def author_id_to_raw(author_id: str) -> str:
    """Strip AUT prefix and leading zeros: 'AUT0005633' -> '5633'."""
    if author_id.startswith("AUT"):
        return str(int(author_id[3:]))
    return author_id


# ── main retrieval class ──────────────────────────────────────────────────────

class DocumentBasedMethod:

    def __init__(self):
        self.all_authors: dict[str, Author] = {}   # AUT-formatted id -> Author
        self.articles:    dict[str, Article] = {}  # DOC-formatted id -> Article
        self.queries:     list[Query]        = []
        self.author_names: dict[str, tuple]  = {}  # AUT-formatted id -> (first, last)

    # ── loaders ───────────────────────────────────────────────────────────────

    def read_queries_from_file(self, query_file: str):
        """
        Read queries from a TSV file: qid <TAB> query_text
        Stores both the id and the text so the readable output can use names.
        """
        self.queries = []
        with open(query_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    qid   = parts[0].strip()
                    qtext = parts[1].strip()
                    self.queries.append(Query(qid, qtext))
        print(f"  Loaded {len(self.queries)} queries")

    def read_author_names(self, authors_tsv: str):
        """
        Read author id -> name mapping from authors.tsv.

        Expected format (with header):
            author_id <TAB> first_name <TAB> last_name <TAB> preferred_name

        author_id may be:
          - already formatted: AUT0005633
          - raw numeric:       5633
        Both are normalised to AUT format for consistent lookup.
        """
        self.author_names = {}
        with open(authors_tsv, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # Skip header line if present
        start = 0
        if lines and lines[0].startswith("author_id") or \
                     lines[0].startswith("expert_id"):
            start = 1

        for line in lines[start:]:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            raw_id     = parts[0].strip()
            first_name = parts[1].strip() if len(parts) > 1 else ""
            last_name  = parts[2].strip() if len(parts) > 2 else ""

            # Normalise id to AUT format regardless of input format
            if raw_id.startswith("AUT"):
                aut_id = raw_id
            else:
                aut_id = raw_to_author_id(raw_id)

            self.author_names[aut_id] = (first_name, last_name)

        print(f"  Loaded {len(self.author_names)} author name mappings")

    def read_all_articles(self, file_path: str):
        """
        Read articles from the TREC corpus file.
        Extracts DOCNO and YEAR for each <DOC> block.
        DOCNO is stored as-is (DOC-prefixed, zero-padded).
        """
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        article = None
        i = 0
        while i < len(lines):
            line = lines[i].strip()

            if line == "<DOCNO>":
                i += 1
                article_id = lines[i].strip()   # e.g. DOC1961892
                article = Article(article_id)
                self.articles[article_id] = article

            elif line == "<YEAR>" and article:
                i += 1
                year_str = lines[i].strip()
                if year_str:
                    try:
                        article.year = int(float(year_str))
                    except ValueError:
                        pass   # leave year as None if unparseable

            i += 1

        print(f"  Loaded {len(self.articles)} articles from TREC corpus")

    def set_authors(self, file_path: str):
        """
        Read the AUTHORS field from the TREC corpus and link authors to articles.
        Author ids in the TREC file are AUT-formatted; stored that way.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        article = None
        i = 0
        while i < len(lines):
            line = lines[i].strip()

            if line == "<DOCNO>":
                i += 1
                article_id = lines[i].strip()
                article = self.articles.get(article_id)

            elif line == "<AUTHORS>" and article:
                i += 1
                raw_authors = lines[i].strip()
                if not raw_authors:
                    i += 1
                    continue

                for raw_id in raw_authors.split(","):
                    raw_id = raw_id.strip()
                    if not raw_id:
                        continue

                    # Normalise to AUT format
                    if raw_id.startswith("AUT"):
                        author_id = raw_id
                    else:
                        author_id = raw_to_author_id(raw_id)

                    if author_id not in self.all_authors:
                        self.all_authors[author_id] = Author(author_id)
                    author = self.all_authors[author_id]

                    # Link author <-> article (avoid duplicates)
                    if article not in author.articles:
                        author.add_article(article)
                    if author not in article.authors:
                        article.add_author(author)

            i += 1

        print(f"  Linked {len(self.all_authors)} unique authors")

    def read_bm25_results(self, file_path: str):
        """
        Read BM25 retrieval results.

        Expected format (standard TREC run):
            query_id Q0 doc_id rank score run_name

        doc_id here is the RAW numeric id (e.g. 1961892), NOT the DOC-prefixed
        id used in the TREC corpus.  We convert it using raw_to_doc_id() so
        the lookup into self.articles always succeeds.
        """
        missing_docs  = 0
        loaded_scores = 0

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                query_id  = parts[0].strip()
                raw_doc   = parts[2].strip()
                rank      = int(parts[3])
                score     = float(parts[4])

                # Convert raw id -> DOC-prefixed id to match self.articles keys
                doc_id = raw_to_doc_id(raw_doc)

                # Create article entry if not already in corpus
                # (some retrieved docs may not be in the TREC file)
                if doc_id not in self.articles:
                    self.articles[doc_id] = Article(doc_id)
                    missing_docs += 1

                article = self.articles[doc_id]
                article.pdqs[query_id]  = score
                article.ranks[query_id] = rank

                # Link article to the matching query object
                for query in self.queries:
                    if query.id == query_id:
                        if article not in query.articles:
                            query.articles.append(article)
                        break

                loaded_scores += 1

        print(f"  Loaded {loaded_scores} BM25 scores")
        if missing_docs:
            print(f"  [warn] {missing_docs} retrieved docs not found in TREC "
                  f"corpus (added with no metadata)")

    def set_authors_of_queries(self):
        """
        For each query, collect all unique authors of retrieved articles.
        """
        for query in self.queries:
            seen = set()
            for article in query.articles:
                for author in article.authors:
                    if author.id not in seen:
                        query.authors.append(author)
                        seen.add(author.id)

    # ── scoring ───────────────────────────────────────────────────────────────

    def score_authors(self,
                      output_id_path:   str,
                      output_name_path: str,
                      aggregation:      str = "sum",
                      phi:              float = 0.97):
        """
        Aggregate per-document BM25 scores into per-author scores and write
        two output files.

        aggregation options:
          "sum"   — sum of all document scores for the author (default)
          "max"   — maximum document score
          "phi"   — rank-weighted sum using geometric decay phi^(rank-1)

        Output file 1 (output_id_path)   — standard TREC run format:
            query_id Q0 author_id rank score RunName

        Output file 2 (output_name_path) — human-readable analysis format:
            query_text <TAB> rank <TAB> author_name <TAB> score
        """
        print(f"\n  Aggregation method: {aggregation}")

        with open(output_id_path,   "w", encoding="utf-8") as f_id, \
             open(output_name_path, "w", encoding="utf-8") as f_name:

            # Header for the readable file
            f_name.write("query_text\trank\tauthor_name\tscore\n")

            for query in self.queries:

                # ── compute PEQ_D for each author ─────────────────────────────
                for author in query.authors:
                    for article in author.articles:

                        # Only consider articles retrieved for this query
                        if query.id not in article.pdqs:
                            continue

                        bm25_score = article.pdqs[query.id]
                        rank       = article.ranks[query.id]

                        if aggregation == "sum":
                            author.PEQ_D += bm25_score

                        elif aggregation == "max":
                            author.PEQ_D = max(author.PEQ_D, bm25_score)

                        elif aggregation == "phi":
                            # Rank-weighted geometric decay
                            rank_factor   = (1 - phi) * (phi ** (rank - 1))
                            author.PEQ_D += rank_factor * bm25_score

                        else:
                            raise ValueError(
                                f"Unknown aggregation '{aggregation}'. "
                                "Choose: 'sum', 'max', 'phi'"
                            )

                # ── sort and write ────────────────────────────────────────────
                query.sort_authors_peqd()

                for rank, author in enumerate(query.sorted_authors, start=1):

                    score = author.PEQ_D

                    # ── output file 1: standard TREC run (author id) ──────────
                    f_id.write(
                        f"{query.id} Q0 {author.id} {rank} "
                        f"{score:.6f} DocumentBased\n"
                    )

                    # ── output file 2: readable (query text + author name) ─────
                    # Look up name; fall back to raw id if not in mapping
                    name_tuple = self.author_names.get(author.id)
                    if name_tuple:
                        first, last = name_tuple
                        author_name = f"{first} {last}".strip() or author.id
                    else:
                        author_name = author.id

                    f_name.write(
                        f"{query.text}\t{rank}\t{author_name}\t{score:.6f}\n"
                    )

                # ── reset PEQ_D for this query's authors ──────────────────────
                for author in query.authors:
                    author.PEQ_D = 0.0

        # Final global reset (safety — in case method is called multiple times)
        for author in self.all_authors.values():
            author.PEQ_D = 0.0

        print(f"  Results (id-based)   -> {output_id_path}")
        print(f"  Results (name-based) -> {output_name_path}")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    global BM25_RESULTS_PATH, OUTPUT_ID_PATH, OUTPUT_NAME_PATH
    import argparse
    parser = argparse.ArgumentParser(description="Sum publication scores for each expert")
    parser.add_argument("system", choices=["bm25","colbertv2.512","sbert","specter2","bgem3.8192"])
    parser.add_argument("publication_run")
    args = parser.parse_args()
    BM25_RESULTS_PATH = args.publication_run
    os.makedirs("data/EF_System/runs",exist_ok=True)
    OUTPUT_ID_PATH = f"data/EF_System/runs/res.db.{args.system}.publications.both.titleabstract.agg-sum.txt"
    OUTPUT_NAME_PATH = OUTPUT_ID_PATH + ".readable"
    method = DocumentBasedMethod()

    print("Loading queries …")
    method.read_queries_from_file(QUERIES_PATH)

    print("\nLoading author name mappings …")
    method.read_author_names(AUTHORS_TSV_PATH)

    print("\nLoading TREC corpus (articles + years) …")
    method.read_all_articles(TREC_CORPUS_PATH)

    print("\nLinking authors to articles …")
    method.set_authors(TREC_CORPUS_PATH)

    print("\nLoading BM25 results …")
    method.read_bm25_results(BM25_RESULTS_PATH)

    print("\nLinking authors to queries …")
    method.set_authors_of_queries()

    print("\nScoring authors …")
    method.score_authors(
        output_id_path   = OUTPUT_ID_PATH,
        output_name_path = OUTPUT_NAME_PATH,
        aggregation      = "sum",   # change to "max" or "phi" to try other methods
        phi              = 0.97,    # only used when aggregation="phi"
    )

    print("\nDone.")


if __name__ == "__main__":
    main()




