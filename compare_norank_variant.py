from __future__ import annotations

import math
import os
import sys
from collections import defaultdict

# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

CAPTURES = ("c1", "c2", "c3")

# Preference qrels built WITH the norank label, one per capture.
WITH_FILES = {
    "c1": "data/EF_System/qrels/qrels_preference_zero_clicked_c1.txt",
    "c2": "data/EF_System/qrels/qrels_preference_zero_clicked_c2.txt",
    "c3": "data/EF_System/qrels/qrels_preference_zero_clicked_c3.txt",
}

# Preference qrels built WITHOUT the norank label.
NO_FILES = {
    "c1": "data/EF_System/qrels/qrels_preference_zero_clicked_norank_c1.txt",
    "c2": "data/EF_System/qrels/qrels_preference_zero_clicked_norank_c2.txt",
    "c3": "data/EF_System/qrels/qrels_preference_zero_clicked_norank_c3.txt",
}

# The SERP capture, used only to say whether a lost expert had a rank.
# Set an entry to None to skip that part of the report for that capture.
SERP_FILES = {
    "c1": "data/EF_System/serp/serp_Sep_trec.txt",
    "c2": "data/EF_System/serp/serp_Feb_trec.txt",
    "c3": "data/EF_System/serp/serp_Aug_trec.txt",
}

# The click-derived reference, for the coverage denominator.
REF_FILES = {
    "c1": "data/EF_System/qrels/qrels_binary_c1.txt",
    "c2": "data/EF_System/qrels/qrels_binary_c2.txt",
    "c3": "data/EF_System/qrels/qrels_binary_c3.txt",
}

OUT_REPORT = "data/EF_System/pref/norank_variant_comparison.txt"

# ════════════════════════════════════════════════════════════════════════════


def load_qrels(path):
    q = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            g = float(p[3])
            if g > 0:
                q[p[0]][p[2]] = g
    return dict(q)


def load_ranks(path):
    r = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            try:
                r[p[0]][p[2]] = int(p[3])
            except ValueError:
                pass
    return dict(r)


def spearman(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")

    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    return num / (dx * dy) if dx and dy else float("nan")


def dist(v):
    if not v:
        return "n/a"
    s = sorted(v)

    def q(p):
        return s[min(int(p * len(s)), len(s) - 1)]
    return ("min {:.3f}  p25 {:.3f}  med {:.3f}  p75 {:.3f}  max {:.3f}"
            .format(s[0], q(.25), q(.5), q(.75), s[-1]))


def compare(capture, A):
    with_path = WITH_FILES[capture]
    no_path = NO_FILES[capture]
    for p in (with_path, no_path):
        if not os.path.isfile(p):
            A("  MISSING: {}".format(p))
            A("  Run build_pref_qrels.py with both variants first.")
            return

    W = load_qrels(with_path)
    N = load_qrels(no_path)

    serp_path = SERP_FILES.get(capture)
    ranks = (load_ranks(serp_path)
             if serp_path and os.path.isfile(serp_path) else {})

    ref_path = REF_FILES.get(capture)
    ref = (load_qrels(ref_path)
           if ref_path and os.path.isfile(ref_path) else {})

    pw = set((q, e) for q in W for e in W[q])
    pn = set((q, e) for q in N for e in N[q])
    pr = set((q, e) for q in ref for e in ref[q])

    A("")
    A("1. COVERAGE")
    A("-" * 74)
    A("  {:<26}{:>10}{:>14}".format("variant", "queries", "judged pairs"))
    A("  {:<26}{:>10,}{:>14,}".format("with norank", len(W), len(pw)))
    A("  {:<26}{:>10,}{:>14,}".format("no norank", len(N), len(pn)))
    if pr:
        A("  {:<26}{:>10,}{:>14,}".format(
            "binary reference", len(ref), len(pr)))
    lost = pw - pn
    gained = pn - pw
    A("")
    A("  pairs lost by dropping norank        : {:,} ({:.1%} of with-norank)"
      .format(len(lost), len(lost) / float(len(pw) or 1)))
    if gained:
        A("  pairs gained                         : {:,}".format(len(gained)))
        A("      an expert can gain a positive grade only if dropping the")
        A("      norank losses lifted its Delta above the threshold; check")
        A("      these individually if the count is large.")
    if pr:
        A("  coverage of the reference, with      : {:.1%}".format(
            len(pw & pr) / float(len(pr) or 1)))
        A("  coverage of the reference, without   : {:.1%}".format(
            len(pn & pr) / float(len(pr) or 1)))

    A("")
    A("2. WHO IS LOST")
    A("-" * 74)
    if ranks:
        no_rank = sum(1 for q, e in lost if ranks.get(q, {}).get(e) is None)
        has_rank = len(lost) - no_rank
        A("  lost experts with NO captured rank   : {:,} ({:.1%})".format(
            no_rank, no_rank / float(len(lost) or 1)))
        A("  lost experts WITH a captured rank    : {:,} ({:.1%})".format(
            has_rank, has_rank / float(len(lost) or 1)))
        A("")
        A("      The first group is expected: those experts can only ever")
        A("      appear through norank observations.  The second is not, and")
        A("      means a ranked expert lost its only positive evidence when")
        A("      the norank losses were removed.  If it is large, the two")
        A("      variants differ by more than the unranked population.")
    else:
        A("  (SERP not found, so the split by captured rank is skipped)")

    A("")
    A("3. HOW MUCH THE SURVIVORS MOVE")
    A("-" * 74)
    both = sorted(pw & pn)
    diffs = [N[q][e] - W[q][e] for q, e in both]
    if diffs:
        up = sum(1 for d in diffs if d > 1e-9)
        down = sum(1 for d in diffs if d < -1e-9)
        same = len(diffs) - up - down
        A("  pairs judged by both                 : {:,}".format(len(both)))
        A("    grade rises without norank         : {:,} ({:.1%})".format(
            up, up / float(len(diffs))))
        A("    grade falls                        : {:,} ({:.1%})".format(
            down, down / float(len(diffs))))
        A("    unchanged                          : {:,} ({:.1%})".format(
            same, same / float(len(diffs))))
        A("  mean change                          : {:+.4f}".format(
            sum(diffs) / len(diffs)))
        A("  absolute change                      : {}".format(
            dist([abs(d) for d in diffs])))
        A("")
        A("      A rise is the expected direction: removing norank removes")
        A("      losses, so Delta increases for the ranked experts that were")
        A("      being beaten by unranked ones.")

    A("")
    A("4. DOES THE ORDER OF EXPERTS SURVIVE?")
    A("-" * 74)
    rhos, identical, compared = [], 0, 0
    for q in sorted(set(W) & set(N)):
        shared = [e for e in W[q] if e in N[q]]
        if len(shared) < 3:
            continue
        compared += 1
        a = [W[q][e] for e in shared]
        b = [N[q][e] for e in shared]
        r = spearman(a, b)
        if r == r:
            rhos.append(r)
        oa = sorted(shared, key=lambda e: (-W[q][e], e))
        ob = sorted(shared, key=lambda e: (-N[q][e], e))
        if oa == ob:
            identical += 1
    if rhos:
        A("  queries compared (>= 3 shared experts): {:,}".format(compared))
        A("  identical expert ordering            : {:,} ({:.1%})".format(
            identical, identical / float(compared or 1)))
        A("  per-query Spearman rho               : {}".format(dist(rhos)))
        A("  mean rho                             : {:.4f}".format(
            sum(rhos) / len(rhos)))
        A("")
        A("      This is the property that matters if the qrels are used to")
        A("      rank systems rather than to score them.  A high rho with a")
        A("      large coverage loss means the two variants disagree about")
        A("      WHICH experts are judged far more than about their order.")


def main():
    L, A = [], None
    A = L.append
    A("PREFERENCE QRELS: UNRANKED CLICKS INCLUDED OR REMOVED")
    A("=" * 74)
    A("The 'no norank' variant drops every observation made by a clicked")
    A("expert with no captured rank.  That removes those experts from the")
    A("file, and also removes the losses they imposed on ranked experts, so")
    A("the ranked experts' grades change as well.  Both effects are below.")

    for capture in CAPTURES:
        A("")
        A("=" * 74)
        A("CAPTURE {}".format(capture.upper()))
        A("=" * 74)
        compare(capture, A)

    A("")
    A("=" * 74)
    A("WHAT TO DO WITH THIS")
    A("=" * 74)
    A("  The question is not which variant is correct, since neither can be")
    A("  checked against the truth.  It is whether the choice changes the")
    A("  experimental outcome.  Score both variants with the retrieval runs")
    A("  and compare the system orderings: if they agree, the choice can be")
    A("  reported as immaterial and either file used; if they disagree, the")
    A("  disagreement is itself the result and both must be reported.")

    txt = "\n".join(L)
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print("\nreport -> {}".format(OUT_REPORT))


if __name__ == "__main__":
    main()