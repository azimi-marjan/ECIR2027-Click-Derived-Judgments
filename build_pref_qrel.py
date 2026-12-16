from __future__ import annotations

import math
import os
import sys
from collections import defaultdict


# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

BASE = ("data")

CAPTURES = {
    "c1": {
        "preferences": BASE + "/EF_System/pref/preferences_c1_timelex-perquery.tsv",
        "reference": BASE + "/EF_System/qrels/qrels_binary_c1.txt",
    },
    "c2": {
        "preferences": BASE + "/EF_System/pref/preferences_c2_timelex-perquery.tsv",
        "reference": BASE + "/EF_System/qrels/qrels_binary_c2.txt",
    },
    "c3": {
        "preferences": BASE + "/EF_System/pref/preferences_c3_timelex-perquery.tsv",
        "reference": BASE + "/EF_System/qrels/qrels_binary_c3.txt",
    },
}

OUTPUT_DIR = BASE + "/EF_System/pref"

# Assigned from CAPTURES immediately before each build.
IN_PREFS = None
REFERENCE_QRELS = None
OUT_QRELS = None
OUT_QRELS_LAPL = None
OUT_REPORT = None

# Source/raw 398 was discarded upstream; source/raw 399 was retained and
# relabelled as final 398. Final qid 399 must therefore never occur here.
FINAL_QID_TO_REJECT = "399"

# Must match build_preferences.py.
#   ("strong", "exam", "next", "norank")  primary
#   ("strong", "exam")                    strict cascade, drop unmatched
PRIMARY_LABELS = ("strong", "exam", "next", "norank")
#PRIMARY_LABELS = ("strong", "exam", "next")
# Which preference labels count as evidence.
#   with_norank : unranked clicked experts contribute preferences
#   no_norank   : they are dropped entirely, so neither they nor the
#                 losses they impose on ranked experts are counted
 
# Population over which the per-query shift and max are computed.
#   "clicked"  experts with L > 0                    (recommended)
#   "all"      every expert appearing in any pair
SHIFT_POPULATION = "clicked"

# Experts that only ever appear as the non-preferred member.
#   "zero"   gain 0.0, an explicit negative judgment  (recommended)
#   "grade"  give them their Delta-gain
#   "drop"   omit them; they stay unjudged
SKIPPED_ONLY_POLICY = "zero"

# Clicked experts present in REFERENCE_QRELS but absent from the preference
# set (whole examined set clicked, or deepest click at the last rank).
#   "report"  count them and print; leave them unjudged  
#   "floor"   grade them at the query's minimum positive gain
MISSING_POLICY = "report"

WRITE_LAPLACE = True

# Queries to print a full worked table for.  Put the genetic-engineering qid
# here so the grades can sit beside the other four schemes.
EXAMPLE_QIDS = []          # e.g. ["123"]; empty -> the three busiest
N_EXAMPLE_QUERIES = 3

GAIN_FMT = "{:.6f}"

# ════════════════════════════════════════════════════════════════════════════


# ── the two gain maps, isolated so they can be unit-tested ──────────────────

def delta_gains(L, R, population):
    """Max-normalised Sakai-Zeng Delta-gain for one query.

    L, R        : dict expert -> session count
    population  : the experts over which shift and max are computed

    Returns (gains, detail); detail carries D, shift and GV per expert so
    that the arithmetic can be printed and checked by hand.
    """
    pop = list(population)
    if not pop:
        return {}, {}

    D = {e: L.get(e, 0) - R.get(e, 0) for e in pop}
    shift = max(0.0, 1.0 - min(D.values()))

    # D + shift + 1 >= 2 always, so GV >= 1 > 0 and the max is safe.
    GV = {e: math.log(D[e] + shift + 1.0, 2.0) for e in pop}
    mx = max(GV.values())

    return ({e: GV[e] / mx for e in pop},
            {"shift": shift, "D": D, "GV": GV, "max_GV": mx})


def laplace_gains(L, R, population):
    """Sensitivity only: Beta(1,1)-smoothed win rate, (L+1)/(L+R+2).

    Not normalised.  Each expert's grade depends on its own evidence alone,
    so no expert reaches 1.0 and none reaches 0.0.
    """
    return {e: (L.get(e, 0) + 1.0) / (L.get(e, 0) + R.get(e, 0) + 2.0)
            for e in population}


# ── input ───────────────────────────────────────────────────────────────────

def load_preferences(path, labels):
    """Accumulate L and R per (qid, expert) from preferences.tsv.

    Both directions of a conflicted pair are added, exactly as recorded.
    No pair is filtered, no winner is picked, no threshold is applied.
    """
    Lq = defaultdict(lambda: defaultdict(int))
    Rq = defaultdict(lambda: defaultdict(int))
    ranks = defaultdict(dict)
    per_label = {c: 0 for c in labels}
    n_rows = n_dir = n_conflict = obs = 0
    seen_rows = set()

    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        idx = {name: i for i, name in enumerate(header)}
        need = (["qid", "a", "b", "rank_a", "rank_b"]
                + ["{}_{}".format(c, d) for c in labels
                   for d in ("ab", "ba")])
        missing = [c for c in need if c not in idx]
        if missing:
            sys.exit("preferences.tsv is missing columns: {}\n"
                     "PRIMARY_LABELS here must match build_preferences.py."
                     .format(missing))

        for line_no, line in enumerate(f, 2):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(header):
                raise ValueError(
                    "{} line {} has {} columns; expected {}."
                    .format(path, line_no, len(parts), len(header)))
            n_rows += 1
            qid = parts[idx["qid"]].strip()
            a = parts[idx["a"]].strip()
            b = parts[idx["b"]].strip()
            if qid == FINAL_QID_TO_REJECT:
                raise ValueError(
                    "{} contains final qid 399 at line {}. The strict "
                    "398/399 policy was not applied upstream."
                    .format(path, line_no))
            if not qid or not a or not b:
                raise ValueError("{} line {} has an empty qid or expert id."
                                 .format(path, line_no))
            if a == b:
                raise ValueError("{} line {} compares an expert with itself."
                                 .format(path, line_no))
            if not a < b:
                raise ValueError(
                    "{} line {} is not in canonical a < b order."
                    .format(path, line_no))
            row_key = (qid, a, b)
            if row_key in seen_rows:
                raise ValueError(
                    "{} contains duplicate pair {} at line {}."
                    .format(path, row_key, line_no))
            seen_rows.add(row_key)

            for who, col in ((a, "rank_a"), (b, "rank_b")):
                v = parts[idx[col]].strip()
                if v:
                    try:
                        rank = int(v)
                    except ValueError:
                        raise ValueError(
                            "{} line {} has invalid rank {!r}."
                            .format(path, line_no, v))
                    if not 1 <= rank <= 50:
                        raise ValueError(
                            "{} line {} has rank {} outside 1..50."
                            .format(path, line_no, rank))
                    old = ranks[qid].get(who)
                    if old is not None and old != rank:
                        raise ValueError(
                            "{} gives expert {} two ranks for qid {}: {} and {}."
                            .format(path, who, qid, old, rank))
                    ranks[qid][who] = rank

            ab = ba = 0
            for c in labels:
                try:
                    x = int(parts[idx["{}_ab".format(c)]])
                    y = int(parts[idx["{}_ba".format(c)]])
                except ValueError:
                    raise ValueError(
                        "{} line {} has a non-integer preference count."
                        .format(path, line_no))
                if x < 0 or y < 0:
                    raise ValueError(
                        "{} line {} has a negative preference count."
                        .format(path, line_no))
                per_label[c] += x + y
                ab += x
                ba += y
            if ab == 0 and ba == 0:
                continue
            n_dir += 1
            if ab > 0 and ba > 0:
                n_conflict += 1
            obs += ab + ba

            # multiplicity preserved: session counts enter directly
            Lq[qid][a] += ab
            Rq[qid][b] += ab
            Lq[qid][b] += ba
            Rq[qid][a] += ba

    stats = {"rows": n_rows, "pairs_with_direction": n_dir,
             "conflicted_pairs": n_conflict, "observations": obs,
             "per_label": per_label}
    return Lq, Rq, ranks, stats


def load_reference_qrels(path):
    """qid -> set of experts with a non-zero gain."""
    ref = defaultdict(set)
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            p = line.split()
            if len(p) < 4:
                raise ValueError("{} line {} is malformed."
                                 .format(path, line_no))
            if p[0] == FINAL_QID_TO_REJECT:
                raise ValueError(
                    "{} contains final qid 399 at line {}."
                    .format(path, line_no))
            try:
                g = float(p[3])
            except ValueError:
                raise ValueError("{} line {} has an invalid gain."
                                 .format(path, line_no))
            key = (p[0], p[2])
            if key in seen:
                raise ValueError("{} contains duplicate qrel {}."
                                 .format(path, key))
            seen.add(key)
            if g > 0:
                ref[p[0]].add(p[2])
    return ref


# ── self-test ───────────────────────────────────────────────────────────────

def self_test():
    out, state = [], {"ok": True}

    def check(name, got, want, tol=1e-9):
        if isinstance(want, float):
            good = abs(got - want) <= tol
        else:
            good = got == want
        state["ok"] = state["ok"] and good
        out.append("  [{}] {}".format("PASS" if good else "FAIL", name))
        if not good:
            out.append("        expected {}".format(want))
            out.append("        got      {}".format(got))

    out.append("SELF-TEST OF THE GAIN MAPS")
    out.append("=" * 70)

    # Alistair's blackboard case: A three times on the left only; B once on
    # the left and twice on the right; C only ever on the right.
    L = {"A": 3, "B": 1, "C": 0}
    R = {"A": 0, "B": 2, "C": 3}
    out.append("")
    out.append("1. blackboard case  L={A:3,B:1,C:0}  R={A:0,B:2,C:3}")

    g_all, d_all = delta_gains(L, R, ["A", "B", "C"])
    check("Delta values", d_all["D"], {"A": 3, "B": -1, "C": -3})
    check("shift = 1 - min D = 4", d_all["shift"], 4.0)
    check("A is the maximum, so g(A) = 1", g_all["A"], 1.0)
    check("ordering A > B > C", g_all["A"] > g_all["B"] > g_all["C"], True)
    check("mixed evidence never reaches 1.0", g_all["B"] < 1.0, True)
    out.append("      whole population : A {:.3f}  B {:.3f}  C {:.3f}".format(
        g_all["A"], g_all["B"], g_all["C"]))

    g_clk, d_clk = delta_gains(L, R, ["A", "B"])
    check("clicked-only shift = 2", d_clk["shift"], 2.0)
    check("restricting the population changes B's grade",
          abs(g_clk["B"] - g_all["B"]) > 1e-6, True)
    check("but never the ordering", g_clk["A"] > g_clk["B"], True)
    out.append("      clicked only     : A {:.3f}  B {:.3f}".format(
        g_clk["A"], g_clk["B"]))
    out.append("      Alistair's intuition was roughly 0.8 / 0.3 / 0.1.  The")
    out.append("      clicked-only population is much closer to it, which is")
    out.append("      a second argument for SHIFT_POPULATION = 'clicked'.")

    out.append("")
    out.append("2. normalisation preserves order and is scale-free")
    g2, _ = delta_gains({"X": 10, "Y": 4, "Z": 1},
                        {"X": 0, "Y": 1, "Z": 6}, ["X", "Y", "Z"])
    check("max is exactly 1.0", max(g2.values()), 1.0)
    check("all gains in (0, 1]",
          all(0.0 < v <= 1.0 for v in g2.values()), True)
    check("order follows Delta", g2["X"] > g2["Y"] > g2["Z"], True)

    out.append("")
    out.append("3. degenerate query: equal Delta collapses to Binary")
    g3, _ = delta_gains({"P": 2, "Q": 2}, {"P": 1, "Q": 1}, ["P", "Q"])
    check("every gain is 1.0", sorted(g3.values()), [1.0, 1.0])

    out.append("")
    out.append("4. multiplicity matters: 100 observations are not 1")
    ga, _ = delta_gains({"A": 1, "B": 0}, {"A": 0, "B": 1}, ["A", "B"])
    gb, _ = delta_gains({"A": 100, "B": 0}, {"A": 0, "B": 100}, ["A", "B"])
    check("the margin widens the gap", gb["B"] < ga["B"], True)

    out.append("")
    out.append("5. Laplace sensitivity reproduces the blackboard numbers")
    lg = laplace_gains(L, R, ["A", "B", "C"])
    check("A: (3+1)/(3+0+2) = 0.8", lg["A"], 0.8)
    check("B: (1+1)/(1+2+2) = 0.4", lg["B"], 0.4)
    check("C: (0+1)/(0+3+2) = 0.2", lg["C"], 0.2)
    check("no expert reaches 1.0", all(v < 1.0 for v in lg.values()), True)

    out.append("")
    out.append("ALL PASS" if state["ok"]
               else "FAILURES PRESENT -- do not use the output")
    return state["ok"], "\n".join(out)


# ── helpers ─────────────────────────────────────────────────────────────────

def spearman(xs, ys):
    """Spearman rho with average ranks for ties.  No SciPy."""
    n = len(xs)
    if n < 3:
        return float("nan")

    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    return num / (dx * dy) if dx and dy else float("nan")


def dist(vals):
    if not vals:
        return "n/a"
    v = sorted(vals)

    def q(p):
        return v[min(int(p * len(v)), len(v) - 1)]
    return ("min {:.3f}  p25 {:.3f}  med {:.3f}  p75 {:.3f}  "
            "p95 {:.3f}  max {:.3f}".format(v[0], q(.25), q(.5), q(.75),
                                            q(.95), v[-1]))


# ── main ────────────────────────────────────────────────────────────────────

def build_one(capture):
    ok, report = self_test()
    print(report + "\n")
    if not ok:
        sys.exit("Self-test failed; the gain map is wrong.")
    if SHIFT_POPULATION not in ("clicked", "all"):
        sys.exit("SHIFT_POPULATION must be 'clicked' or 'all'")
    if SKIPPED_ONLY_POLICY not in ("zero", "grade", "drop"):
        sys.exit("SKIPPED_ONLY_POLICY must be 'zero', 'grade' or 'drop'")
    if MISSING_POLICY not in ("report", "floor"):
        sys.exit("MISSING_POLICY must be 'report' or 'floor'")

    Lq, Rq, ranks, stats = load_preferences(IN_PREFS, PRIMARY_LABELS)
    print("Loaded {:,} rows, {:,} pairs with a direction, {:,} observations"
          .format(stats["rows"], stats["pairs_with_direction"],
                  stats["observations"]))

    ref = load_reference_qrels(REFERENCE_QRELS) if REFERENCE_QRELS else {}
    if ref:
        print("Reference qrels: {:,} queries, {:,} non-zero pairs"
              .format(len(ref), sum(len(v) for v in ref.values())))

    qrels_delta, qrels_lapl = {}, {}
    detail_by_q = {}
    n_degenerate = n_neg_delta = 0
    n_skipped_only = n_skipped_written = 0
    n_missing = n_missing_floored = n_extra = 0
    all_gains, rho_pairs = [], []

    for qid in sorted(set(list(Lq.keys()) + list(Rq.keys())),
                      key=lambda q: int(q) if q.isdigit() else 0):
        L, R = Lq[qid], Rq[qid]
        everyone = sorted(set(list(L.keys()) + list(R.keys())))
        #clicked = [e for e in everyone if L.get(e, 0) > 0]
        clicked = [e for e in everyone if e in ref.get(qid, set())]
        skipped_only = [e for e in everyone if e not in ref.get(qid, set())]
        #skipped_only = [e for e in everyone if L.get(e, 0) == 0]
        n_skipped_only += len(skipped_only)

        population = clicked if SHIFT_POPULATION == "clicked" else everyone
        if not population:
            continue

        gains, detail = delta_gains(L, R, population)
        detail_by_q[qid] = detail

        if len(gains) > 1 and len(set(round(v, 9)
                                      for v in gains.values())) == 1:
            n_degenerate += 1
        n_neg_delta += sum(1 for e in clicked if detail["D"][e] < 0)

        out = {e: gains[e] for e in clicked}

        if SKIPPED_ONLY_POLICY != "drop" and skipped_only:
            if SKIPPED_ONLY_POLICY == "zero":
                for e in skipped_only:
                    out[e] = 0.0
            else:
                g2, _ = delta_gains(L, R, everyone)
                for e in skipped_only:
                    out[e] = g2[e]
            n_skipped_written += len(skipped_only)

        if ref:
            r = ref.get(qid, set())
            nz = set(e for e, g in out.items() if g > 0)
            miss = r - nz
            n_missing += len(miss)
            n_extra += len(nz - r)
            if miss and MISSING_POLICY == "floor":
                pos = [g for g in out.values() if g > 0]
                floor = min(pos) if pos else 1.0
                for e in miss:
                    out[e] = floor
                    n_missing_floored += 1

        qrels_delta[qid] = out
        all_gains.extend(v for v in out.values() if v > 0)

        if WRITE_LAPLACE:
            lp = laplace_gains(L, R, population)
            lout = {e: lp[e] for e in clicked}
            if SKIPPED_ONLY_POLICY == "zero":
                for e in skipped_only:
                    lout[e] = 0.0
            elif SKIPPED_ONLY_POLICY == "grade":
                lp2 = laplace_gains(L, R, everyone)
                for e in skipped_only:
                    lout[e] = lp2[e]
            qrels_lapl[qid] = lout
            if len(clicked) >= 3:
                rho = spearman([gains[e] for e in clicked],
                               [lp[e] for e in clicked])
                if rho == rho:                       # not NaN
                    rho_pairs.append(rho)

    def write_qrels(path, table):
        n = 0
        seen = set()
        with open(path, "w", encoding="utf-8") as f:
            for qid in sorted(table,
                              key=lambda q: int(q) if q.isdigit() else 0):
                if qid == FINAL_QID_TO_REJECT:
                    raise AssertionError("Final qid 399 reached qrel output.")
                positive = [g for g in table[qid].values() if g > 0]
                if not positive:
                    raise AssertionError(
                        "Query {} has no positive gain.".format(qid))
                for e in sorted(table[qid],
                                key=lambda x: (-table[qid][x], x)):
                    key = (qid, e)
                    if key in seen:
                        raise AssertionError(
                            "Duplicate qrel output pair {}.".format(key))
                    seen.add(key)
                    gain = table[qid][e]
                    if not 0.0 <= gain <= 1.0:
                        raise AssertionError(
                            "Gain outside [0,1] for {}: {}."
                            .format(key, gain))
                    f.write("{} 0 {} {}\n".format(
                        qid, e, GAIN_FMT.format(gain)))
                    n += 1
        return n

    n_delta = write_qrels(OUT_QRELS, qrels_delta)
    n_lapl = write_qrels(OUT_QRELS_LAPL, qrels_lapl) if WRITE_LAPLACE else 0

    # ── report ─────────────────────────────────────────────────────────────
    d, A = [], None
    A = d.append
    A("PREFERENCE-DERIVED QRELS: MAX-NORMALISED SAKAI-ZENG DELTA-GAIN")
    A("=" * 74)
    A("  D(e)  = L(e) - R(e)                 sessions, multiplicity kept")
    A("  shift = max(0, 1 - min D)           per query")
    A("  GV(e) = log2(D + shift + 1)         Sakai and Zeng")
    A("  g(e)  = GV(e) / max_j GV(j)         added here; [0,1] scale")
    A("")
    A("Configuration")
    A("-" * 74)
    A("  primary labels          : {}".format(", ".join(PRIMARY_LABELS)))
    A("  one-beyond rule         : {}".format(
        "INCLUDED" if "next" in PRIMARY_LABELS else "excluded"))
    A("  unranked clicked expert : {}".format(
        "INCLUDED" if "norank" in PRIMARY_LABELS else "excluded"))
    A("  shift / max population  : {}".format(SHIFT_POPULATION))
    A("  skipped-only experts    : {}".format(SKIPPED_ONLY_POLICY))
    A("  filtering               : none (no support, co-exam, DA or DSR)")
    A("")
    A("Input")
    A("-" * 74)
    A("  pair rows read                       : {:,}".format(stats["rows"]))
    A("  pairs expressing a direction         : {:,}".format(
        stats["pairs_with_direction"]))
    A("  pairs with BOTH directions           : {:,} ({:.1%})".format(
        stats["conflicted_pairs"],
        stats["conflicted_pairs"] / float(stats["pairs_with_direction"] or 1)))
    A("  directional session observations     : {:,}".format(
        stats["observations"]))
    for c in PRIMARY_LABELS:
        A("    {:<8} {:>10,} ({:.1%})".format(
            c, stats["per_label"][c],
            stats["per_label"][c] / float(stats["observations"] or 1)))
    A("")
    A("Output")
    A("-" * 74)
    A("  queries graded                       : {:,}".format(len(qrels_delta)))
    A("  graded (query, expert) pairs         : {:,}".format(n_delta))
    A("  of which non-zero                    : {:,}".format(len(all_gains)))
    A("  gain distribution (non-zero)  : {}".format(dist(all_gains)))
    if WRITE_LAPLACE:
        A("  sensitivity file entries             : {:,}".format(n_lapl))
    A("")
    A("Things that must be reported, not hidden")
    A("-" * 74)
    A("  queries where every gain is 1.0      : {:,} ({:.1%})".format(
        n_degenerate, n_degenerate / float(len(qrels_delta) or 1)))
    A("      the scheme collapses to Binary on these, exactly as")
    A("      Rank-Frequency does when a query has one distinct click count")
    A("  clicked experts with D < 0           : {:,}".format(n_neg_delta))
    A("      mixed evidence; these are the experts this scheme grades low")
    A("      and Binary grades 1.0, which is the point of the scheme")
    A("  skipped-only experts seen            : {:,}".format(n_skipped_only))
    A("  skipped-only experts written         : {:,} (policy '{}')".format(
        n_skipped_written, SKIPPED_ONLY_POLICY))
    A("")
    if ref:
        A("Non-zero set against {}".format(os.path.basename(REFERENCE_QRELS)))
        A("-" * 74)
        A("  in reference, missing here           : {:,}".format(n_missing))
        A("      a clicked expert produces no preference only when the whole")
        A("      examined set was clicked, or the deepest click sat at the")
        A("      last captured rank")
        A("  here, absent from reference          : {:,}".format(n_extra))
        if MISSING_POLICY == "floor":
            A("  floored at the query minimum         : {:,}".format(
                n_missing_floored))
        if n_missing == 0 and n_extra == 0:
            A("  -> the non-zero sets AGREE; requirement 8 satisfied")
        else:
            A("  -> the non-zero sets DIFFER. With MISSING_POLICY='report',")
            A("     this is retained and reported rather than manufacturing")
            A("     a positive preference grade without preference evidence.")
        A("")
    if rho_pairs:
        A("Sensitivity: Delta-gain against Laplace win rate")
        A("-" * 74)
        A("  per-query Spearman rho  : {}".format(dist(rho_pairs)))
        A("  mean rho                : {:.4f}".format(
            sum(rho_pairs) / len(rho_pairs)))
        A("      a high rho means the conclusions do not depend on which")
        A("      preference-to-grade map is chosen, which is the claim this")
        A("      sensitivity analysis exists to support")
        A("")

    chosen = [q for q in EXAMPLE_QIDS if q in qrels_delta]
    if not chosen:
        chosen = sorted(qrels_delta,
                        key=lambda q: -len(qrels_delta[q]))[:N_EXAMPLE_QUERIES]

    for qid in chosen:
        det = detail_by_q[qid]
        A("-" * 74)
        A("Query {}: {} graded experts, shift = {:.0f}, max GV = {:.4f}"
          .format(qid, len(qrels_delta[qid]), det["shift"], det["max_GV"]))
        A("  {:<12} {:>5} {:>6} {:>6} {:>6} {:>8} {:>8} {:>8}".format(
            "expert", "rank", "L", "R", "D", "GV", "g_delta", "g_lapl"))
        order = sorted(qrels_delta[qid],
                       key=lambda e: (-qrels_delta[qid][e], e))
        for e in order[:12]:
            L, R = Lq[qid].get(e, 0), Rq[qid].get(e, 0)
            gv = det["GV"].get(e)
            A("  {:<12} {:>5} {:>6} {:>6} {:>6} {:>8} {:>8} {:>8}".format(
                e, ranks.get(qid, {}).get(e, "-"), L, R, L - R,
                "{:.4f}".format(gv) if gv is not None else "-",
                "{:.4f}".format(qrels_delta[qid][e]),
                "{:.4f}".format(qrels_lapl[qid][e])
                if WRITE_LAPLACE and e in qrels_lapl.get(qid, {}) else "-"))
        A("")

    text = "\n".join(d) + "\n"
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report + "\n\n" + text)
    print(text)
    print("qrels (primary)     -> {}".format(OUT_QRELS))
    if WRITE_LAPLACE:
        print("qrels (sensitivity) -> {}".format(OUT_QRELS_LAPL))
    print("report              -> {}".format(OUT_REPORT))


def main():
    global IN_PREFS, REFERENCE_QRELS
    global OUT_QRELS, OUT_QRELS_LAPL, OUT_REPORT

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for capture in ("c1", "c2", "c3"):
        cfg = CAPTURES[capture]
        IN_PREFS = cfg["preferences"]
        REFERENCE_QRELS = cfg["reference"]
        OUT_QRELS = os.path.join(
            OUTPUT_DIR,
            "qrels_preference_delta_{}.txt".format(capture))
        OUT_QRELS_LAPL = os.path.join(
            OUTPUT_DIR,
            "qrels_preference_laplace_{}.txt".format(capture))
        OUT_REPORT = os.path.join(
            OUTPUT_DIR,
            "qrels_preference_report_{}.txt".format(capture))

        for label, path in (("preference", IN_PREFS),
                            ("reference qrel", REFERENCE_QRELS)):
            if not os.path.isfile(path):
                sys.exit("Missing {} file for {}: {}"
                         .format(label, capture.upper(), path))

        print("\n" + "=" * 74)
        print("BUILDING PREFERENCE QRELS FOR {}".format(capture.upper()))
        build_one(capture)


if __name__ == "__main__":
    main()
