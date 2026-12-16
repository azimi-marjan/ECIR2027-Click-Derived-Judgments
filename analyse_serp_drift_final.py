from __future__ import annotations

import csv
import math
import os
import re
from collections import Counter, OrderedDict, defaultdict

# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

UP      = "data/EF_System"
OUT_DIR = os.path.join(UP, "serps/fig")

SNAPSHOTS = OrderedDict([
    ("Sep 2025", os.path.join(UP, "serps/_all_queries_ranked_Sep.csv")),
    ("Feb 2026", os.path.join(UP, "serps/_all_queries_ranked_Feb.csv")),
    ("Aug 2026", os.path.join(UP, "serps/_all_queries_ranked_Aug.csv")),
])

# One ranked expert file per capture, in standard six-column TREC format.
# These are read directly by the missing-rank analysis. Adjust the names if
# yours differ. All three files are required.
TRECS = OrderedDict([
    ("Sep 2025", os.path.join(UP, "serps/serp_Sep_trec.txt")),
    ("Feb 2026", os.path.join(UP, "serps/serp_Feb_trec.txt")),
    ("Aug 2026", os.path.join(UP, "serps/serp_Aug_trec.txt")),
])

GAP_MONTHS = {("Sep 2025", "Feb 2026"): 5,
              ("Feb 2026", "Aug 2026"): 6,
              ("Sep 2025", "Aug 2026"): 11}

QRELS_BIN = os.path.join(UP, "qrels/qrels_binary_c1.txt")
RBO_P = (0.90, 0.95, 0.98)
OVERLAP_DEPTHS = (10, 20, 50)
DEPTH = 50

MAKE_FIGURES = True

# LNCS text width is 122 mm.  Figures are drawn at their printed width so
# fonts appear at their nominal size when included at width=\textwidth.
LNCS_WIDTH_IN = 4.80

# ════════════════════════════════════════════════════════════════════════════


KEEP_SOURCE_QID = "399"
DROP_SOURCE_QUERY = os.environ.get("FAE_DROP_QUERY", "")   # two internal spaces
KEEP_SOURCE_QUERY = os.environ.get("FAE_KEEP_QUERY", "")    # one internal space


def canon(q):
    """Canonical query text for cross-capture matching after source filtering."""
    return re.sub(r"\s+", " ", str(q).strip().lower())


def source_query(q):
    """Normalize case/edge whitespace only; preserve internal whitespace."""
    return str(q).strip().lower()


def norm_qid(raw):
    """Map a retained source qid to its final evaluation qid.

    The ranked files and qrels normally already use final qids. If a source
    file still contains retained source qid 399, map it to final qid 398.
    """
    q = str(raw).strip()
    if q.isdigit():
        q = str(int(q))
    return "398" if q == KEEP_SOURCE_QID else q


def load_snapshot(path):
    """Load one raw CSV under the strict duplicate-query policy.

    Returns
    -------
    snap : dict
        canonical query text -> [profile_id] ordered by *displayed* rank
    ranks : dict
        canonical query text -> [displayed rank] aligned with ``snap``
    audit : dict
        raw rows seen, retained rows, dropped source-398 rows, and retained
        source-399 duplicate-query rows.

    The source-398 and source-399 query texts canonicalize to the same string,
    so the source-398 rows MUST be removed before ``canon()`` is applied.
    """
    rows = defaultdict(list)
    seen = dropped_398 = kept_399 = 0

    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            seen += 1
            raw_q = source_query(r["query"])

            # Exact source-level duplicate rule.  Do this BEFORE canon().
            if raw_q == DROP_SOURCE_QUERY:
                dropped_398 += 1
                continue
            if raw_q == KEEP_SOURCE_QUERY:
                kept_399 += 1

            rows[canon(raw_q)].append((int(r["rank"]), r["profile_id"]))

    snap, ranks = {}, {}
    for q, vals in rows.items():
        vals = sorted(vals, key=lambda x: x[0])
        snap[q] = [pid for rank, pid in vals]
        ranks[q] = [rank for rank, pid in vals]

    audit = {
        "seen": seen,
        "retained": sum(len(v) for v in rows.values()),
        "dropped_source_398": dropped_398,
        "retained_source_399": kept_399,
    }
    return snap, ranks, audit


# ── measures ────────────────────────────────────────────────────────────────

def rbo_ext(a, b, p):
    """Rank-biased overlap, extrapolated form for uneven truncated lists
    (Webber, Moffat and Zobel, 2010, Eq. 32)."""
    if not a or not b:
        return 0.0
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    ls, ll = len(s), len(l)
    seen_s, seen_l = set(), set()
    overlap = 0
    x = [0] * (ll + 1)
    for d in range(1, ll + 1):
        if d <= ls:
            e = s[d - 1]
            if e in seen_l:
                overlap += 1
            seen_s.add(e)
        e = l[d - 1]
        if e in seen_s:
            overlap += 1
        seen_l.add(e)
        x[d] = overlap
    xs, xl = x[ls], x[ll]

    total = sum((x[d] / float(d)) * (p ** d) for d in range(1, ll + 1))
    total += sum((xs * (d - ls) / float(ls * d)) * (p ** d)
                 for d in range(ls + 1, ll + 1))
    total *= (1 - p) / p
    total += ((xl - xs) / float(ll) + xs / float(ls)) * (p ** ll)
    return total


def overlap_at(a, b, k):
    sa, sb = set(a[:k]), set(b[:k])
    if not sa and not sb:
        return float("nan")
    return len(sa & sb) / float(max(len(sa), len(sb)))


def dist(v):
    v = sorted(v)
    n = len(v)

    def q(f):
        return v[min(int(f * n), n - 1)]
    return (v[0], q(.25), q(.5), q(.75), v[-1], sum(v) / n)


def displacement_stats(pairs, left_by_band):
    """Everything the displacement figure and its caption have to quote."""
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    dd = [b - a for a, b in pairs]
    n = len(dd)
    mode_val, mode_n = Counter(dd).most_common(1)[0]
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((a - mx) * (b - my) for a, b in pairs)
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    fit_rmse = math.sqrt(
        sum((b - (slope * a + intercept)) ** 2 for a, b in pairs) / n
    )
    by_band = defaultdict(list)
    for a, b in pairs:
        by_band[min((a - 1) // 10, 4)].append(b - a)
    bands = {}
    for k, v in by_band.items():
        gone, tot = left_by_band[k]
        bands[k] = (sum(v) / len(v), 100.0 * gone / tot, len(v))
    return {
        "n": n,
        "mode": mode_val,
        "mode_pct": 100.0 * mode_n / n,
        # n is odd for the observed data (16,293), so this is the exact median
        "median": sorted(dd)[n // 2],
        "mean": sum(dd) / n,
        "deeper": 100.0 * sum(1 for x in dd if x > 0) / n,
        "shallower": 100.0 * sum(1 for x in dd if x < 0) / n,
        "same": 100.0 * sum(1 for x in dd if x == 0) / n,
        "slope": slope,
        "intercept": intercept,
        "r": sxy / math.sqrt(sxx * syy),
        "displacement_rmse": math.sqrt(
            sum((b - a) ** 2 for a, b in pairs) / n
        ),
        "fit_rmse": fit_rmse,
        "crossover": intercept / (1.0 - slope) if slope < 1 else float("nan"),
        "bands": bands,
    }


# ── analysis ────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    loaded = OrderedDict((k, load_snapshot(v)) for k, v in SNAPSHOTS.items())
    snaps = OrderedDict((k, v[0]) for k, v in loaded.items())
    snap_ranks = OrderedDict((k, v[1]) for k, v in loaded.items())
    snap_audit = OrderedDict((k, v[2]) for k, v in loaded.items())
    L = []
    A = L.append
    A("=" * 78)
    A("SERP DRIFT ACROSS THREE CAPTURES OF THE SAME QUERIES")
    A("=" * 78)

    # 1. snapshot summary
    A("")
    A("1. SNAPSHOTS")
    A("-" * 78)
    A("  {:<12}{:>10}{:>10}{:>14}{:>16}".format(
        "capture", "queries", "rows", "at depth 50", "mean depth"))
    for name, s in snaps.items():
        depths = [max(snap_ranks[name][q])
                  for q in s if snap_ranks[name][q]]
        A("  {:<12}{:>10,}{:>10,}{:>14,}{:>16.1f}".format(
            name, len(s), sum(len(v) for v in s.values()),
            sum(1 for d in depths if d >= DEPTH),
            sum(depths) / float(len(depths))))
    A("")
    A("  Mean depth is averaged over the queries with results in each")
    A("  capture (528 for August), not over all 529 canonical queries.")
    A("")
    A("  Strict duplicate policy applied before query canonicalisation:")
    A("    source 398 is discarded;")
    A("    source 399 is retained as final qid 398.")
    for name, au in snap_audit.items():
        A("  {:<12} raw seen {:>6,}; retained {:>6,}; dropped source 398 {:>3,}; "
          "retained source 399 {:>3,}".format(
              name, au["seen"], au["retained"],
              au["dropped_source_398"], au["retained_source_399"]))
    A("")
    A("  Observed depths are similar across captures.  This does not prove")
    A("  that any capture is historically complete or that an absent expert")
    A("  was necessarily below rank 50 at interaction time.")
    A("")
    A("  Ranking integrity audit:")
    for name in snaps:
        gap_queries = 0
        repeated_rows = 0
        for q, pids in snaps[name].items():
            ranks = snap_ranks[name][q]
            if ranks != list(range(1, len(ranks) + 1)):
                gap_queries += 1
            repeated_rows += len(pids) - len(set(pids))
        A("    {:<10} non-contiguous queries {:>3,}; repeated profiles {:>3,}"
          .format(name, gap_queries, repeated_rows))
        if repeated_rows:
            raise ValueError(
                "{} contains {} repeated profile rows; RBO requires unique "
                "ranked items".format(name, repeated_rows)
            )

    # 2. pairwise agreement
    pairs = [("Sep 2025", "Feb 2026"), ("Feb 2026", "Aug 2026"),
             ("Sep 2025", "Aug 2026")]
    per_pair_rbo = {}
    A("")
    A("2. PAIRWISE AGREEMENT")
    A("-" * 78)
    hdr = "  {:<24}{:>7}".format("comparison", "n")
    for p in RBO_P:
        hdr += "{:>12}".format("RBO p={}".format(p))
    for k in OVERLAP_DEPTHS:
        hdr += "{:>10}".format("ovl@{}".format(k))
    hdr += "{:>10}".format("top-1")
    A(hdr)
    for a, b in pairs:
        sa, sb = snaps[a], snaps[b]
        shared = sorted(set(sa) & set(sb))
        rbos = {p: [] for p in RBO_P}
        ovl = {k: [] for k in OVERLAP_DEPTHS}
        top1 = 0
        for q in shared:
            for p in RBO_P:
                rbos[p].append(rbo_ext(sa[q], sb[q], p))
            for k in OVERLAP_DEPTHS:
                v = overlap_at(sa[q], sb[q], k)
                if v == v:
                    ovl[k].append(v)
            if sa[q] and sb[q] and sa[q][0] == sb[q][0]:
                top1 += 1
        per_pair_rbo[(a, b)] = rbos
        row = "  {:<24}{:>7,}".format("{} vs {}".format(a, b), len(shared))
        for p in RBO_P:
            row += "{:>12.4f}".format(sum(rbos[p]) / len(rbos[p]))
        for k in OVERLAP_DEPTHS:
            row += "{:>10.4f}".format(sum(ovl[k]) / len(ovl[k]))
        row += "{:>9.1f}%".format(100.0 * top1 / len(shared))
        A(row)
    A("")
    A("  RBO weights the top of the ranking: p = 0.90 concentrates on the")
    A("  first ten results, 0.95 on the first twenty, 0.98 on the first")
    A("  fifty.  Overlap at depth k is the per-query share of the two result")
    A("  sets that is common, ignoring order, averaged over queries.")
    A("  All drift/agreement/displacement calculations above use raw profile_id")
    A("  identifiers, so they are independent of identifier-mapping loss.")

    # 3. drift against elapsed time
    A("")
    A("3. DOES DRIFT GROW WITH THE GAP?")
    A("-" * 78)
    A("  {:<24}{:>8}{:>14}{:>14}".format(
        "comparison", "months", "RBO p=0.98", "1 - RBO"))
    dis = {}
    for a, b in pairs:
        m = GAP_MONTHS[(a, b)]
        r = sum(per_pair_rbo[(a, b)][0.98]) / len(per_pair_rbo[(a, b)][0.98])
        dis[(a, b)] = 1 - r
        A("  {:<24}{:>8}{:>14.4f}{:>14.4f}".format(
            "{} vs {}".format(a, b), m, r, 1 - r))
    A("")
    A("  Sum of the two interval disagreements : {:.4f}".format(
        dis[pairs[0]] + dis[pairs[1]]))
    A("  Direct capture 1-3 disagreement       : {:.4f}".format(
        dis[pairs[2]]))
    A("  The interval disagreements are not additive: their sum exceeds")
    A("  the direct capture 1-3 disagreement. With only three captures,")
    A("  this comparison does not identify the trajectories of individual")
    A("  ranking changes between observations.")

    # 4. rank displacement, first vs last
    A("")
    A("4. WHERE DID DISPLAYED PROFILES MOVE?  September against August")
    A("-" * 78)
    sa, sb = snaps["Sep 2025"], snaps["Aug 2026"]
    ranks_a = snap_ranks["Sep 2025"]
    ranks_b = snap_ranks["Aug 2026"]
    shared = sorted(set(sa) & set(sb))
    moves, stayed, entered, left = [], 0, 0, 0
    displacement_pairs = []
    left_by_band = defaultdict(lambda: [0, 0])      # band -> [left, total]
    gaps_a = gaps_b = repeats_a = repeats_b = 0
    for q in shared:
        # Use original displayed ranks, not positions after loading/filtering.
        # Rows are rank-sorted, so setdefault keeps the shallowest rank if a
        # profile is repeated within a query.
        ra, rb = {}, {}
        for pid, rank in zip(sa[q], ranks_a[q]):
            if pid in ra:
                repeats_a += 1
            ra.setdefault(pid, rank)
        for pid, rank in zip(sb[q], ranks_b[q]):
            if pid in rb:
                repeats_b += 1
            rb.setdefault(pid, rank)

        if ranks_a[q] != list(range(1, len(ranks_a[q]) + 1)):
            gaps_a += 1
        if ranks_b[q] != list(range(1, len(ranks_b[q]) + 1)):
            gaps_b += 1

        for pid, r1 in ra.items():
            band = min((r1 - 1) // 10, 4)
            left_by_band[band][1] += 1
            r2 = rb.get(pid)
            if r2 is None:
                left += 1
                left_by_band[band][0] += 1
            else:
                stayed += 1
                moves.append(r2 - r1)
                displacement_pairs.append((r1, r2))
        entered += sum(1 for pid in rb if pid not in ra)
    A("  queries with non-contiguous displayed ranks:")
    A("    capture 1: {:,}   capture 3: {:,}".format(gaps_a, gaps_b))
    A("  repeated profile rows within shared queries:")
    A("    capture 1: {:,}   capture 3: {:,}".format(repeats_a, repeats_b))
    A("")
    tot = stayed + left
    A("  occurrences in the September top 50 : {:,}".format(tot))
    A("    still present in August           : {:,} ({:.1f}%)".format(
        stayed, 100.0 * stayed / tot))
    A("    gone from the top 50              : {:,} ({:.1f}%)".format(
        left, 100.0 * left / tot))
    A("  occurrences new in August           : {:,}".format(entered))
    mn, q1, med, q3, mx, mean = dist(moves)
    A("")
    A("  Rank change for those present in both (positive = moved deeper):")
    A("    min {}   p25 {}   median {}   p75 {}   max {}   mean {:+.2f}"
      .format(mn, q1, med, q3, mx, mean))
    A("    unchanged          : {:,} ({:.1f}%)".format(
        sum(1 for m in moves if m == 0),
        100.0 * sum(1 for m in moves if m == 0) / len(moves)))
    A("    moved by <= 2 ranks: {:,} ({:.1f}%)".format(
        sum(1 for m in moves if abs(m) <= 2),
        100.0 * sum(1 for m in moves if abs(m) <= 2) / len(moves)))
    A("    moved beyond +-30 (shown in the end bins of the figure): {:,}"
      .format(sum(1 for m in moves if abs(m) > 30)))

    stats = displacement_stats(displacement_pairs, left_by_band)
    A("")
    A("  Numbers the text and caption quote:")
    A("    mode {:+d} ({:.1f}%)   median {:+d}   mean {:+.2f}".format(
        stats["mode"], stats["mode_pct"], stats["median"], stats["mean"]))
    A("    moved deeper {:.1f}%   shallower {:.1f}%   unchanged {:.1f}%".format(
        stats["deeper"], stats["shallower"], stats["same"]))
    A("    trend line: rank_Aug = {:.3f} * rank_Sep + {:.2f}".format(
        stats["slope"], stats["intercept"]))
    A("    Pearson r {:.3f}".format(stats["r"]))
    A("    RMS displacement from no-change diagonal {:.2f} ranks".format(
        stats["displacement_rmse"]))
    A("    RMS residual around fitted line {:.2f} ranks".format(
        stats["fit_rmse"]))
    A("    the trend crosses the diagonal at rank {:.1f}".format(
        stats["crossover"]))
    A("")
    A("  Why the retained-occurrence distribution is asymmetric:")
    A("    {:<10}{:>14}{:>16}{:>10}".format(
        "band", "mean change", "% left top 50", "n"))
    for k in sorted(stats["bands"]):
        lo, hi = k * 10 + 1, min(k * 10 + 10, DEPTH)
        mean_k, gone_k, n_k = stats["bands"][k]
        A("    {:<10}{:>14.2f}{:>15.1f}%{:>10,}".format(
            "{}-{}".format(lo, hi), mean_k, gone_k, n_k))
    A("")
    A("    Occurrences retained from initial ranks 1-30 move deeper on")
    A("    average. At ranks 41-50, the survivor-only mean is strongly")
    A("    negative, but {:.1f}% of occurrences starting in that band leave"
      .format(stats["bands"][4][1]))
    A("    the captured top 50 and therefore have no later rank. The negative")
    A("    mean for this band describes only retained occurrences and should")
    A("    not be interpreted as movement of the complete initial population.")

    # 5. clicked experts without a captured rank
    A("")
    A("5. CLICKED EXPERTS WITHOUT A CAPTURED RANK")
    A("-" * 78)

    def load_ranked(path):
        """Return final qid -> set of expert identifiers with a rank."""
        out = defaultdict(set)
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) >= 4:
                    out[norm_qid(p[0])].add(p[2])
        return out

    ranked_by_capture = OrderedDict()
    for name, path in TRECS.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(
                "ranked expert file for {} not found: {}".format(name, path)
            )
        ranked_by_capture[name] = load_ranked(path)

    clicked = defaultdict(set)
    with open(QRELS_BIN, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4 and float(p[3]) > 0:
                clicked[norm_qid(p[0])].add(p[2])

    pairs_all = [(q, e) for q, experts in clicked.items() for e in experts]
    total = len(pairs_all)

    def has_rank(name, qid, expert):
        return expert in ranked_by_capture[name].get(qid, set())

    A("  clicked (query, expert) pairs : {:,}".format(total))
    A("")
    A("  without a captured rank, by capture:")
    missing_by_capture = {}
    for name in ranked_by_capture:
        n_missing = sum(
            1 for qid, expert in pairs_all
            if not has_rank(name, qid, expert)
        )
        missing_by_capture[name] = n_missing
        A("    {:<10} {:>6,}  ({:.1f}%)".format(
            name, n_missing, 100.0 * n_missing / total))

    missing_sep = [
        (qid, expert) for qid, expert in pairs_all
        if not has_rank("Sep 2025", qid, expert)
    ]
    n_missing_sep = len(missing_sep)
    in_feb = sum(
        1 for qid, expert in missing_sep
        if has_rank("Feb 2026", qid, expert)
    )
    in_aug = sum(
        1 for qid, expert in missing_sep
        if has_rank("Aug 2026", qid, expert)
    )
    in_any_later = sum(
        1 for qid, expert in missing_sep
        if (has_rank("Feb 2026", qid, expert)
            or has_rank("Aug 2026", qid, expert))
    )
    lost_by_aug = sum(
        1 for qid, expert in pairs_all
        if (has_rank("Sep 2025", qid, expert)
            and not has_rank("Aug 2026", qid, expert))
    )

    A("")
    A("  of the {:,} pairs without a rank in September:".format(
        n_missing_sep))
    A("    ranked in February        : {:,} ({:.1f}%)".format(
        in_feb, 100.0 * in_feb / n_missing_sep))
    A("    ranked in August          : {:,} ({:.1f}%)".format(
        in_aug, 100.0 * in_aug / n_missing_sep))
    A("    ranked in either          : {:,} ({:.1f}%)".format(
        in_any_later, 100.0 * in_any_later / n_missing_sep))
    A("    ranked in no capture      : {:,} ({:.1f}%)".format(
        n_missing_sep - in_any_later,
        100.0 * (n_missing_sep - in_any_later) / n_missing_sep))
    A("")
    A("  ranked in September but not in August: {:,}".format(lost_by_aug))
    A("  Later captures gain some ranked evidence but can lose other")
    A("  previously ranked pairs; the per-capture totals show the net effect.")
    A("")
    A("  Recovery in a later ranked file demonstrates a change in available")
    A("  rank evidence. Absence from every capture does NOT establish that an")
    A("  expert was historically below rank 50; the historical displayed rank")
    A("  is unknown unless it was recorded at interaction time.")

    # 6. drift by query size
    A("")
    A("6. DRIFT BY QUERY SIZE  (September against August, RBO p = 0.98)")
    A("-" * 78)
    rows = []
    for q in shared:
        initial_depth = max(snap_ranks["Sep 2025"][q])
        rows.append((initial_depth, rbo_ext(sa[q], sb[q], 0.98)))
    bands = [(1, 5), (6, 20), (21, 49), (50, 50)]
    A("  {:<18}{:>10}{:>14}".format("September depth", "queries", "mean RBO"))
    for lo, hi in bands:
        sel = [r for d, r in rows if lo <= d <= hi]
        if sel:
            A("  {:<18}{:>10,}{:>14.4f}".format(
                "{}-{}".format(lo, hi) if lo != hi else str(lo),
                len(sel), sum(sel) / len(sel)))
    A("")
    A("  Shallow queries return few experts, so a single change moves RBO a")
    A("  long way; deep queries average over more positions.  Read the")
    A("  bands against each other with that in mind.")

    text = "\n".join(L)
    with open(os.path.join(OUT_DIR, "serp_drift_report.txt"), "w") as f:
        f.write(text + "\n")
    print(text)

    if MAKE_FIGURES:
        make_figures(snaps, per_pair_rbo, pairs, displacement_pairs,
                     rows, left_by_band)
    return per_pair_rbo


def make_figures(snaps, per_pair_rbo, pairs, displacement_pairs,
                 size_rows, left_by_band):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; figures skipped")
        return

    plt.rcParams.update({"font.size": 8, "axes.grid": True,
                         "grid.alpha": .25, "grid.linewidth": .5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    COLS = ["#1f4e79", "#c0392b", "#27ae60"]
    written = []

    def cap_label(a, b):
        no = {"Sep 2025": 1, "Feb 2026": 2, "Aug 2026": 3}
        return "captures {}\u2013{}".format(no[a], no[b])

    # Figure 1: cumulative distribution of per-query RBO.
    fig, axes = plt.subplots(1, 3, figsize=(LNCS_WIDTH_IN, 1.8),
                             sharey=True)
    for ax, p in zip(axes, RBO_P):
        for (a, b), col in zip(pairs, COLS):
            v = sorted(per_pair_rbo[(a, b)][p])
            n = len(v)
            # empirical CDF: steps from 1/n to 1
            ax.step(v, [(i + 1) / float(n) for i in range(n)], where="post",
                    lw=1.0, color=col, label=cap_label(a, b))
        ax.set_xlabel("RBO, p = {}".format(p), fontsize=7)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("share of queries", fontsize=7)
    axes[0].legend(fontsize=5.8, loc="upper left", frameon=False,
                   handlelength=1.2)
    fig.tight_layout(pad=.3)
    path = os.path.join(OUT_DIR, "fig_drift_rbo.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    written.append(path)

    # Figure 2: overlap at increasing depth.  Depth is quantitative, so
    # joining the points is appropriate here.
    fig, ax = plt.subplots(figsize=(LNCS_WIDTH_IN * .6, 1.9))
    ks = list(range(1, DEPTH + 1))
    for (a, b), col in zip(pairs, COLS):
        sa, sb = snaps[a], snaps[b]
        shared = sorted(set(sa) & set(sb))
        means = []
        for k in ks:
            vals = [overlap_at(sa[q], sb[q], k) for q in shared]
            vals = [v for v in vals if v == v]
            means.append(sum(vals) / len(vals))
        ax.plot(ks, means, lw=1.0, color=col, label=cap_label(a, b))
    ax.set_xlabel("depth k", fontsize=7)
    ax.set_ylabel("mean overlap at k", fontsize=7)
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=5.8, loc="lower right", frameon=False)
    fig.tight_layout(pad=.3)
    path = os.path.join(OUT_DIR, "fig_drift_overlap.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    written.append(path)

    # Figure 3: compact two-panel displacement figure for LNCS.
    # Panel (a) accumulates observations outside [-30, 30] in the endpoint
    # bins rather than silently dropping them.  Panel (b) uses bars only for
    # mean rank movement; the departure percentages are text labels, avoiding
    # both a connected ordinal line and a second y-axis.
    st = displacement_stats(displacement_pairs, left_by_band)
    BLUE, RED, GREEN, GREY = "#1f4e79", "#c0392b", "#238b45", "#555555"

    fig, axes = plt.subplots(1, 2, figsize=(LNCS_WIDTH_IN, 2.35))
    fig.subplots_adjust(left=.12, right=.99, bottom=.23, top=.84,
                        wspace=.50)

    # (a) Rank-change distribution among query--profile occurrences
    # retained in both captures.
    ax = axes[0]
    moves = [b - a for a, b in displacement_pairs]
    plot_limit = 30
    clipped_moves = [max(-plot_limit, min(plot_limit, m)) for m in moves]
    bins = [x - .5 for x in range(-plot_limit, plot_limit + 2)]
    ax.hist(clipped_moves, bins=bins, color=BLUE, alpha=.88,
            edgecolor="none")
    ax.axvline(st["mode"], color=GREY, lw=1.0, ls=":",
               label="mode {:+d}".format(st["mode"]))
    ax.axvline(st["median"], color=GREEN, lw=1.0, ls="-.",
               label="median {:+d}".format(st["median"]))
    ax.axvline(st["mean"], color=RED, lw=1.1,
               label="mean {:+.2f}".format(st["mean"]))
    ax.set_xlim(-plot_limit - .5, plot_limit + .5)
    ax.set_xticks([-30, -15, 0, 15, 30])
    ax.set_xticklabels([u"\u2264\u221230", u"\u221215", "0", "15",
                        u"\u226530"])
    ax.set_xlabel("rank change (positive = deeper)")
    ax.set_ylabel("occurrences")
    ax.set_title("(a) Rank-change distribution", fontsize=8)
    # upper left: the left tail is low, so this corner is empty
    ax.legend(fontsize=6.3, frameon=False, loc="upper left",
              handlelength=1.4, handletextpad=.4)

    # (b) Censoring by initial displayed-rank band.
    ax = axes[1]
    bands = sorted(st["bands"])
    labels = ["{}\u2013{}".format(k * 10 + 1, min(k * 10 + 10, DEPTH))
              for k in bands]
    means = [st["bands"][k][0] for k in bands]
    departed = [st["bands"][k][1] for k in bands]
    bars = ax.bar(range(len(bands)), means, color=BLUE, alpha=.88,
                  width=.76)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_xlabel("rank band in capture 1")
    ax.set_ylabel("mean rank change\n(positive = deeper)")
    ax.set_title("(b) Censoring by initial rank", fontsize=8)
    ymin = min(means) - 1.2
    ymax = max(means) + 2.6
    ax.set_ylim(ymin, ymax)
    label_y = ymax - .20
    for rect, pct in zip(bars, departed):
        ax.text(rect.get_x() + rect.get_width() / 2.0, label_y,
                "left\n{:.1f}%".format(pct), ha="center", va="top",
                fontsize=5.8, color=RED)

    # Save Figure 3.  These lines were missing in the previous version, so
    # the figure was built and discarded and the old PDF stayed on disk.
    for ext in ("pdf", "png"):
        path = os.path.join(OUT_DIR, "fig_drift_displacement." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.02)
        written.append(path)
    plt.close(fig)

    # Figure 4: agreement against elapsed time.  Markers only: the three
    # points are different pairs of captures, not a time series.
    fig, ax = plt.subplots(figsize=(LNCS_WIDTH_IN * .55, 1.9))
    for p, col, mk in zip(RBO_P, COLS, ["o", "s", "^"]):
        xs = [GAP_MONTHS[pr] for pr in pairs]
        ys = [sum(per_pair_rbo[pr][p]) / len(per_pair_rbo[pr][p])
              for pr in pairs]
        ax.plot(xs, ys, marker=mk, ls="none", ms=4, color=col,
                label="RBO, p = {}".format(p))
    ax.set_xlabel("months between captures", fontsize=7)
    ax.set_ylabel("mean RBO", fontsize=7)
    ax.set_xticks(sorted(set(GAP_MONTHS.values())))
    ax.set_ylim(0, 1)
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=5.8, loc="lower left", frameon=False)
    fig.tight_layout(pad=.3)
    path = os.path.join(OUT_DIR, "fig_drift_vs_time.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    written.append(path)

    print("\nfigures written:")
    for p in written:
        print("  " + p)


if __name__ == "__main__":
    if not DROP_SOURCE_QUERY or not KEEP_SOURCE_QUERY:
        raise SystemExit("Set FAE_DROP_QUERY and FAE_KEEP_QUERY from source IDs 398 and 399.")
    main()
