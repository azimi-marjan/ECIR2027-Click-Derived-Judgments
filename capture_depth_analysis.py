from __future__ import annotations

import math
import os
import re
import sys
from collections import OrderedDict, defaultdict


BASE = ("data")

QUERIES_PATH = BASE + "/EF_System/530queries.tsv"
SERP_CAPTURES = OrderedDict([
    ("c1", BASE + "/EF_System/serp/serp_Sep_trec.txt"),
    ("c2", BASE + "/EF_System/serp/serp_Feb_trec.txt"),
    ("c3", BASE + "/EF_System/serp/serp_Aug_trec.txt"),
])
QRELS_DIR = BASE + "/EF_System/qrels/"

CAPTURE = "c3"
ALL_QRELS  = QRELS_DIR + "qrels_ips_0.92_weight_one_{}.txt"
RANK_QRELS = QRELS_DIR + "qrels_ips_0.92_drop_unranked_{}.txt"

DEPTH_BUCKETS = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 25), (26, 49),
                 (50, 10 ** 9)]

# The qid policy of the study: source 398 is discarded, source 399 is
# retained and relabelled 398.  The query file still contains both rows.
SOURCE_QID_TO_DROP = "398"
SOURCE_QID_TO_KEEP = "399"
FINAL_CANONICAL_QID = "398"

MAX_REPORT = 30


def clean_qid(raw):
    q = str(raw).strip()
    return str(int(q)) if q.isdigit() else q


def final_qid(raw):
    """Apply the study's policy, so qid 399 does not appear as empty."""
    q = clean_qid(raw)
    if q == SOURCE_QID_TO_DROP:
        return None
    return FINAL_CANONICAL_QID if q == SOURCE_QID_TO_KEEP else q


def load_queries(path):
    out = OrderedDict()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) < 2:
                continue
            qid = final_qid(parts[0])
            if qid is None:
                continue
            out[qid] = parts[1].strip()
    return out


def load_serp(path):
    ranks = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                r = int(parts[3])
            except ValueError:
                continue
            qid, eid = clean_qid(parts[0]), parts[2].strip()
            prev = ranks[qid].get(eid)
            if prev is None or r < prev:
                ranks[qid][eid] = r
    return ranks


def load_qrels_counts(path):
    counts = defaultdict(int)
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                counts[clean_qid(parts[0])] += 1
    return counts


def ordered(ranks, qid, k=None):
    m = ranks.get(qid, {})
    seq = [e for e, _ in sorted(m.items(), key=lambda kv: kv[1])]
    return tuple(seq[:k]) if k else tuple(seq)


def pearson(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def section_depth(queries, serps, A):
    A("1. CAPTURE DEPTH DISTRIBUTION")
    A("=" * 78)
    A("  How many results each query's captured ranking actually contains.")
    A("  The examined prefix of the preference rule cannot extend past this,")
    A("  so it bounds how much evidence a query can contribute.")
    A("")
    header = "  {:<14}".format("results") + "".join(
        "{:>12}".format(c) for c in serps)
    A(header)
    for lo, hi in DEPTH_BUCKETS:
        label = ("{}".format(lo) if lo == hi
                 else "{}-{}".format(lo, hi) if hi < 10 ** 9
                 else "{}+".format(lo))
        row = "  {:<14}".format(label)
        for cap in serps:
            n = sum(1 for q in queries
                    if lo <= len(serps[cap].get(q, {})) <= hi)
            row += "{:>12}".format("{:,} ({:.1%})".format(
                n, n / float(len(queries) or 1)))
        A(row)
    A("")
    for cap in serps:
        depths = [len(serps[cap].get(q, {})) for q in queries]
        depths.sort()
        n = len(depths)
        A("  {}: median {}  mean {:.1f}  p25 {}  p75 {}  max {}".format(
            cap, depths[n // 2], sum(depths) / float(n or 1),
            depths[n // 4], depths[3 * n // 4], depths[-1]))
    A("")


def section_collisions(queries, serps, A, depth=10):
    A("2. ORDERED PREFIX COLLISIONS, SHORT RANKINGS INCLUDED")
    A("=" * 78)
    A("  Groups of queries whose captured ranking is identical as an")
    A("  ORDERED list.  Unlike the earlier check, a query returning fewer")
    A("  than {} results is compared on the whole of what it returned,".format(
        depth))
    A("  so two shallow queries sharing the same three experts are caught.")
    A("  Short collisions are far weaker evidence of a fault than full-depth")
    A("  ones: three shared experts can be a coincidence of a thin index,")
    A("  ten in order cannot.  The length is printed so the two are not")
    A("  read as the same finding.")
    A("")
    for cap, ranks in serps.items():
        buckets = defaultdict(list)
        for q in queries:
            pref = ordered(ranks, q, depth)
            if pref:
                buckets[pref].append(q)
        groups = sorted((v for v in buckets.values() if len(v) > 1),
                        key=lambda g: -len(ordered(ranks, g[0], depth)))
        A("  capture {}: {} colliding group(s)".format(cap, len(groups)))
        for g in groups[:MAX_REPORT]:
            k = len(ordered(ranks, g[0], depth))
            flag = "  <- FULL DEPTH, investigate" if k >= depth else ""
            A("    {} shared result(s){}".format(k, flag))
            for q in sorted(g, key=lambda x: int(x) if x.isdigit() else 0):
                A("        {:>5}  {!r}".format(q, queries.get(q, "")))
        if len(groups) > MAX_REPORT:
            A("    ... and {:,} more".format(len(groups) - MAX_REPORT))
        A("")


def section_unranked(queries, serps, capture, all_counts, rank_counts, A):
    A("3. DOES SHALLOW CAPTURE EXPLAIN THE UNRANKED CLICKS?")
    A("=" * 78)
    if all_counts is None or rank_counts is None:
        A("  Not run: pass --all-qrels and --rank-qrels.")
        A("  Expected files, for capture {}:".format(capture))
        A("    {}".format(ALL_QRELS.format(capture)))
        A("    {}".format(RANK_QRELS.format(capture)))
        A("")
        return

    ranks = serps.get(capture)
    if not ranks:
        A("  Capture {} not loaded.".format(capture))
        A("")
        return

    rows = []
    for q in queries:
        n_all = all_counts.get(q, 0)
        if n_all == 0:
            continue
        n_rk = rank_counts.get(q, 0)
        rows.append((q, len(ranks.get(q, {})), n_all, n_all - n_rk))

    if not rows:
        A("  No query has clicked pairs in the qrels supplied.")
        A("")
        return

    tot_all = sum(r[2] for r in rows)
    tot_un = sum(r[3] for r in rows)
    A("  capture                         : {}".format(capture))
    A("  queries with clicked pairs      : {:,}".format(len(rows)))
    A("  clicked pairs                   : {:,}".format(tot_all))
    A("  without a captured rank         : {:,} ({:.1%})".format(
        tot_un, tot_un / float(tot_all or 1)))
    A("")
    A("  Unranked rate by capture depth:")
    A("  {:<14}{:>10}{:>14}{:>14}{:>12}".format(
        "results", "queries", "clicked", "unranked", "rate"))
    for lo, hi in DEPTH_BUCKETS:
        sel = [r for r in rows if lo <= r[1] <= hi]
        if not sel:
            continue
        label = ("{}".format(lo) if lo == hi
                 else "{}-{}".format(lo, hi) if hi < 10 ** 9
                 else "{}+".format(lo))
        a = sum(r[2] for r in sel)
        u = sum(r[3] for r in sel)
        A("  {:<14}{:>10,}{:>14,}{:>14,}{:>12.1%}".format(
            label, len(sel), a, u, u / float(a or 1)))
    A("")

    depths = [float(r[1]) for r in rows]
    rates = [r[3] / float(r[2]) for r in rows]
    A("  correlation, depth vs per-query unranked rate : r = {:+.4f}".format(
        pearson(depths, rates)))
    A("")

    deep = [r for r in rows if r[1] >= 50]
    if deep:
        a = sum(r[2] for r in deep)
        u = sum(r[3] for r in deep)
        A("  Among the {:,} queries captured to full depth, {:.1%} of clicks"
          .format(len(deep), u / float(a or 1)))
        A("  are still unranked.  THAT residual is the drift population: it")
        A("  cannot be explained by a short capture, because those captures")
        A("  are not short.  Quote this figure, not the overall rate, when")
        A("  arguing that unranked clicks are relevance evidence whose")
        A("  position was lost.")
        A("")
    shallow = [r for r in rows if r[1] < 10]
    if shallow:
        a = sum(r[2] for r in shallow)
        u = sum(r[3] for r in shallow)
        A("  Among the {:,} queries returning fewer than 10 results, {:.1%}"
          .format(len(shallow), u / float(a or 1)))
        A("  of clicks are unranked.  For these the preference construction")
        A("  rests on an examined prefix a few results long, and the")
        A("  'unranked' label is a property of the capture rather than of")
        A("  the ranking having moved.")
        A("")
    A("  If the two rates differ sharply, the overall 44-50% figure is a")
    A("  mixture of two populations and should be reported as such.  If")
    A("  they are close, capture depth is not the driver and drift stands")
    A("  as the explanation.")
    A("")


def main():
    capture = CAPTURE
    all_path = rank_path = None
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--capture" and i + 1 < len(args):
            capture = args[i + 1]
        elif a == "--all-qrels" and i + 1 < len(args):
            all_path = args[i + 1]
        elif a == "--rank-qrels" and i + 1 < len(args):
            rank_path = args[i + 1]
    if all_path is None:
        all_path = ALL_QRELS.format(capture)
    if rank_path is None:
        rank_path = RANK_QRELS.format(capture)

    queries = load_queries(QUERIES_PATH)
    serps = OrderedDict()
    for cap, p in SERP_CAPTURES.items():
        if os.path.isfile(p):
            serps[cap] = load_serp(p)
    if not serps:
        sys.exit("No SERP files found.")

    all_counts = load_qrels_counts(all_path)
    rank_counts = load_qrels_counts(rank_path)

    d = []
    A = d.append
    A("CAPTURE DEPTH ANALYSIS")
    A("=" * 78)
    A("  queries : {:,}  (qid policy applied: {} discarded, {} kept as {})"
      .format(len(queries), SOURCE_QID_TO_DROP, SOURCE_QID_TO_KEEP,
              FINAL_CANONICAL_QID))
    A("  captures: {}".format(", ".join(serps)))
    A("  all-clicks qrels : {}".format(
        all_path if all_counts is not None else "(not loaded)"))
    A("  ranked-only qrels: {}".format(
        rank_path if rank_counts is not None else "(not loaded)"))
    A("")
    section_depth(queries, serps, A)
    section_collisions(queries, serps, A)
    section_unranked(queries, serps, capture, all_counts, rank_counts, A)

    text = "\n".join(d) + "\n"
    print(text)
    out = "figs"
    if not os.path.isdir(out):
        os.makedirs(out)
    p = os.path.join(out, "capture_depth_analysis.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote {}".format(p))


if __name__ == "__main__":
    main()