from __future__ import annotations

import glob
import math
import os
import random
from collections import defaultdict, OrderedDict


# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

BASE = "data/EF_System"

# ── directories (absolute) ───────────────────────────────────────────────────
QRELS_DIR   = "data/EF_System/qrels/all"
RESULTS_DIR = "data/EF_System/runs"

# ── canonical query set ──────────────────────────────────────────────────────
# Single source of truth for the denominator.  One qid per line, or a TSV whose
# first column is the qid.  Set to "" to fall back to the union of qrels qids
# (not recommended: the columns of the results table stop being comparable).
# Pointing at the raw 530-query file on purpose.  load_topics discards original
# 398, retains original 399, and relabels it as final 398, yielding 529 topics.
TOPICS_PATH = "data/EF_System/530queries.tsv"

# ── qid canonicalisation ─────────────────────────────────────────────────────
# 530queries.tsv contains a whitespace duplicate:
#     398   example  query      (two spaces)
#     399   example query
# Strict non-merging policy:
#   * discard the original query instance 398;
#   * retain original query instance 399;
#   * relabel retained 399 as final qid 398.
# Newly generated qrels are already canonical and therefore contain final 398
# and no 399. Raw retrieval runs still contain both source instances, so their
# loader applies the selection before evaluation.
SOURCE_QID_TO_DROP = "398"
SOURCE_QID_TO_KEEP = "399"
FINAL_CANONICAL_QID = "398"
STRICT_FOLD_CHECK = True

# Populated by the loaders, reported at startup.
FOLD_STATS = OrderedDict()

# ── qrels variants ───────────────────────────────────────────────────────────
# All qrels live in QRELS_DIR.  Only qrels_session_log_continuous_normalized.txt
# is a filename taken from your own script; the rest are the expected names for
# the other gain schemes.  AUTO_DISCOVER_QRELS is left ON so that whatever is
# actually in the directory gets evaluated regardless of how it is named - the
# labels then come from the filename with the "qrels_" prefix stripped.
QRELS = OrderedDict([
    # Binary and Log-Continuous do not use SERP ranks, so evaluate one copy.
    ("binary", BASE + "/qrels/qrels_binary_c1.txt"),
    ("log-continuous", BASE + "/qrels/qrels_log_continuous_c1.txt"),

    # Rank-dependent qrels: the same retained clicks scored with each capture.
    ("IPS-deepest-plus-one-c1", BASE + "/qrels/qrels_ips_0.92_deepest_plus_one_c1.txt"),
    ("IPS-deepest-plus-one-c2", BASE + "/qrels/qrels_ips_0.92_deepest_plus_one_c2.txt"),
    ("IPS-deepest-plus-one-c3", BASE + "/qrels/qrels_ips_0.92_deepest_plus_one_c3.txt"),
    ("IPS-w1-c1", BASE + "/qrels/qrels_ips_0.92_weight_one_c1.txt"),
    ("IPS-w2-c2", BASE + "/qrels/qrels_ips_0.92_weight_one_c2.txt"),
   ("IPS-w3-c3", BASE + "/qrels/qrels_ips_0.92_weight_one_c3.txt"),
    ("IPS-drop-c1", BASE + "/qrels/qrels_ips_0.92_drop_unranked_c1.txt"),
    ("IPS-drop-c2", BASE + "/qrels/qrels_ips_0.92_drop_unranked_c2.txt"),
   ("IPS-drop-c3", BASE + "/qrels/qrels_ips_0.92_drop_unranked_c3.txt"),

    # Produce these three files with the separate Preference builder using the
    # identical strict query-instance policy.
    ("Preference-c1", BASE + "/qrels/qrels_preference_zero_clicked_c1.txt"),
    ("Preference-c2", BASE + "/qrels/qrels_preference_zero_clicked_c2.txt"),
    ("Preference-c3", BASE + "/qrels/qrels_preference_zero_clicked_c3.txt"),
    ("Preference-norank-c1", BASE + "/qrels/qrels_preference_zero_clicked_norank_c1.txt"),
    ("Preference-norank-c2", BASE + "/qrels/qrels_preference_zero_clicked_norank_c2.txt"),
    ("Preference-norank-c3", BASE + "/qrels/qrels_preference_zero_clicked_norank_c3.txt"),
    ("Preference-timelex-c1", BASE + "/qrels/qrels_preference_zero_clicke_timelex_c1.txt"),
    ("Preference-timelex-c2", BASE + "/qrels/qrels_preference_zero_clicke_timelex_c2.txt"),
    ("Preference-timelex-c3", BASE + "/qrels/qrels_preference_zero_clicke_timelex_c3.txt"),
])

AUTO_DISCOVER_QRELS = False        # True -> ignore QRELS above, glob QRELS_DIR

# ── runs ─────────────────────────────────────────────────────────────────────
# All run files live in RESULTS_DIR.  The explicit entries below give the row
# labels used in the paper; AUTO_DISCOVER_RUNS additionally picks up anything
# else in the directory (explicit labels win on a filename clash), so a run
# whose name is not listed here is still evaluated rather than silently absent.
RUNS = OrderedDict([
    
    ("bgem3-best",    "data/EF_System/runs/res.db.bgem3.8192.publications.both.titleabstract.agg-sum.txt"),
    ("bm25-best",    "data/EF_System/runs/res.db.bm25.publications.both.titleabstract.agg-sum.txt"),
    ("colbert-best",    "data/EF_System/runs/res.db.colbertv2.512.publications.both.titleabstract.agg-sum.txt"),
    ("sbert-best",    "data/EF_System/runs/res.db.sbert.publications.both.titleabstract.agg-sum.txt"),
    ("specter-best",    "data/EF_System/runs/res.db.specter2.publications.both.titleabstract.agg-sum.txt"),
    #("FaE",    "data/EF_System/FaE_output_530queries_Sep12_trec.txt"),
    
])
                    
    


AUTO_DISCOVER_RUNS = False
RUN_GLOBS = [
    "data/EF_System/runs/res.*.txt",
    "data/EF_System/runs/*_trec.txt",
]

# ── metric parameters ────────────────────────────────────────────────────────
CUTOFFS            = [5, 10, 20,50,100]
RBP_P              = 0.8
MAIN_CUTOFF        = 10          # cutoff shown in the LaTeX table
BINARISE_THRESHOLD = 0.0          # gain > threshold counts as relevant
AP_DEPTH           = 0            # 0 = full ranking (trec_eval convention)

# ── ties in the run ──────────────────────────────────────────────────────────
# Experts sharing a retrieval score form a tie group: the system expresses no
# preference between them.  Any strict order imposed on such a group comes from
# the evaluator, not the system, and when a group straddles the cutoff it can
# move nDCG@k and P@k.
#
#   "id"        break ties by expert id (the trec_eval convention).  Reproducible
#               but arbitrary, and alphabetical order of AUT ids is unrelated to
#               relevance.
#   "expected"  score the EXPECTED value over a uniformly random permutation
#               within each tie group.  For nDCG, RBP, P@k and R@k this is exact
#               and closed-form by linearity of expectation: a position inside a
#               group contributes the group's mean gain.  Success@k uses the
#               exact hypergeometric probability that no relevant expert lands
#               in the slots available.
#
# MAP and MRR have no equally simple closed form here, so under "expected" they
# are reported as the pessimistic ordering (relevant experts last within a tie)
# and the difference to the optimistic ordering is available per query as the
# columns map_opt / mrr_opt.  Where those two coincide, ties do not affect them.
# SET TO "id" DELIBERATELY.  For a binary qrels every gain is exactly 1, so
# trec_eval's integer parsing is a no-op on it: with id-order tie-breaking the
# binary column is trec_eval-exact, while the continuous columns keep their
# float gains in the same run.  No compatibility flag is needed.
#
# CHECK THE TIE REPORT ONCE.  If "straddle@10" is 0 for every run, no tie group
# crosses the cutoff, id-order costs nothing, and this setting is free.  If it
# is non-zero for any run, the arbitrary alphabetical order of AUT ids is
# deciding part of that run's score: switch to "expected", and say in the paper
# that the binary column then departs from trec_eval by using expected values
# over tied scores.
TIE_HANDLING  = "expected"             # "expected" or "id"
SCORE_TIE_TOL = 1e-9              # scores closer than this count as tied

# Which arbitrary order to impose when TIE_HANDLING is "id".  Both are
# arbitrary with respect to relevance; "file" is preferred because it is at
# least the order the system itself emitted, whereas "id" invents an order from
# alphabetical AUT ids.  Use "id" only when comparing against trec_eval.
TIE_BREAK = "id"                  # "file" or "id"       <- trec_eval order

# ── input validation ─────────────────────────────────────────────────────────
# The RBP residual assumes every unjudged expert could have gain at most 1.  If
# a qrels file contains a gain above 1 - an unnormalised IPS file, say - the
# reported upper bound is not a bound at all, so this is checked rather than
# assumed.
CHECK_GAIN_RANGE = True

# Discrete graded qrels are legitimate but leave RBP undefined as they stand.
# A 1..3 grade scale, for example, is a perfectly good relevance encoding, and
# nDCG handles it directly - DCG and IDCG scale together, so nDCG is invariant
# under multiplying every gain by a constant.  RBP is not: it interprets the
# gain as a degree of satisfaction in [0,1], so grades must first be mapped onto
# the unit interval.
#
#   "auto"  divide every gain in a file by that file's maximum grade, giving a
#           linear map onto [0,1].  This is applied per qrels file, so a 1..3
#           file becomes {0.333, 0.667, 1.0} while a binary or already-
#           normalised file is left untouched.
#   "none"  leave gains alone.  RBP and its residual are then not interpretable
#           for any file whose gains exceed 1, and CHECK_GAIN_RANGE will stop
#           the run.
#
# The divisor defaults to the LARGEST GRADE OBSERVED in the file, which is
# fragile if the top grade happens never to occur.  Declare it explicitly here
# when the scale is known, keyed by filename.
RBP_GAIN_SCALING = "auto"          # "auto" or "none"

# ── query denominator ────────────────────────────────────────────────────────
#   "topics"     average over TOPICS_PATH, identical for every run and every
#                qrels variant.  A query absent from a qrels file scores 0.
#                Required if the columns of the results table are to be
#                compared with each other.
#   "per_qrels"  average over each qrels file's own query set, as
#                eval_continuous.py does.  Columns are then NOT comparable when
#                coverage differs, but this is what the existing numbers used.
QUERY_SET = "topics"               # "topics" or "per_qrels"

# ── legacy reproduction ──────────────────────────────────────────────────────
# Setting this True configures the evaluator to reproduce eval_continuous.py
# exactly, so a port can be verified before any behaviour is changed:
#     per-qrels query denominator, strict duplicate-instance selection,
#     no gain scaling, duplicates tolerated.
# RBP base is directly comparable in either mode; the residual is simply extra.
# The one difference that cannot be reproduced is duplicate experts, which
# eval_continuous.py credits twice.  The "dupes" column of the tie report shows
# whether any run is affected.
LEGACY_MODE = False
GAIN_MAX_OVERRIDE = {
    "qrels_raw_log_discrete.txt": 3.0,   # grades 1..3, declared not inferred
}

# A run must not list the same expert twice for one query: the duplicate would
# be credited twice in nDCG, RBP, AP, precision and recall.  This always
# indicates a fault upstream in run generation.
#   "abort" stop and name the offending run and query
#   "drop"  keep the first occurrence, count the rest, and continue
DUPLICATE_POLICY = "abort"        # "abort" or "drop"

# ── trec_eval compatibility ──────────────────────────────────────────────────
# The core calculations already follow trec_eval:
#   discount   gain / log2(rank + 1)      m_ndcg_cut.c divides by log2(i + 2)
#                                         for zero-based i, i.e. rank + 1
#   gain       the qrels value itself, linear, no 2^rel - 1
#   IDCG       all judged gains sorted descending, truncated at the cutoff
#   MAP        full ranking, divided by the number of judged relevant
#   P@k        divided by k even when the run is shorter
#   recall@k   divided by the number of judged relevant
#   unjudged   counted as gain 0, never as negative evidence
#
# The deliberate deviations are:
#   1. float gains        trec_eval parses relevance as an integer, so a gain of
#                         0.47 becomes 0.  This is why this script exists.
#   2. ties               trec_eval imposes a deterministic docid tie-break;
#                         see TIE_HANDLING above.
#   3. query denominator  averaging over a fixed topic file and scoring missing
#                         queries 0 is trec_eval's -c behaviour, not its default.
#   4. RBP and residuals  absent from trec_eval entirely.
#
# Setting TREC_EVAL_COMPAT = True removes deviations 1 and 2: gains are floored
# to integers and ties are broken by id.  Run the BINARY qrels in this mode and
# compare against
#     trec_eval -c -m ndcg_cut.10 -m map -m recip_rank -m P.10 qrels run
# to demonstrate that the evaluator reproduces trec_eval, which licenses the
# claim that the continuous results differ only because of the gains and not
# because of a reimplementation.
TREC_EVAL_COMPAT = False

# Populated by load_run, reported at startup.
TIE_STATS = OrderedDict()

# ── significance ─────────────────────────────────────────────────────────────
RUN_SIGNIFICANCE  = True
BASELINE_RUN      = "bm25-best"
SIG_METRICS       = ["ndcg@{}".format(MAIN_CUTOFF), "rbp", "map"]
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED    = 42
SIG_LEVEL         = 0.05

# ── output ───────────────────────────────────────────────────────────────────
OUTPUT_DIR      = "data/EF_System/eval_out"
WRITE_PER_QUERY = True

# Which qrels become columns of the LaTeX table, by label.  Under
# AUTO_DISCOVER_QRELS the labels are filenames with "qrels_" stripped, so leave
# this empty to use every qrels found, and fill it in once the labels are known.
LATEX_QRELS     = []
LATEX_METRICS   = ["ndcg@{}".format(MAIN_CUTOFF), "rbp", "map"]

# ════════════════════════════════════════════════════════════════════════════


METRIC_LABELS = {
    "rbp":      "RBP",
    "rbp_res":  "RBP resid.",
    "map":      "MAP",
    "mrr":      "MRR",
}


def metric_label(m: str) -> str:
    if m in METRIC_LABELS:
        return METRIC_LABELS[m]
    if m.startswith("ndcg@"):
        return "nDCG@" + m.split("@")[1]
    if m.startswith("p@"):
        return "P@" + m.split("@")[1]
    if m.startswith("r@"):
        return "R@" + m.split("@")[1]
    if m.startswith("succ@"):
        return "Succ@" + m.split("@")[1]
    return m


def all_metric_keys() -> list:
    keys = ["ndcg@{}".format(k) for k in CUTOFFS]
    keys += ["rbp", "rbp_res", "map", "mrr", "map_opt", "mrr_opt"]
    keys += ["p@{}".format(k) for k in CUTOFFS]
    keys += ["r@{}".format(k) for k in CUTOFFS]
    keys += ["succ@{}".format(k) for k in CUTOFFS]
    return keys


# ── qid normalisation ────────────────────────────────────────────────────────

def norm_qid(raw) -> str:
    """
    Normalise formatting only. Duplicate-instance selection is loader-specific
    and is deliberately not performed here.
    """
    q = str(raw).strip()
    if q.isdigit():
        q = str(int(q))
    return q


def select_raw_topic_or_run_qid(raw):
    """Discard source 398; retain source 399 under final label 398."""
    qid = norm_qid(raw)
    if qid == SOURCE_QID_TO_DROP:
        return None
    if qid == SOURCE_QID_TO_KEEP:
        return FINAL_CANONICAL_QID
    return qid


def assert_no_folded(container, where: str) -> None:
    """Loud failure if discarded source qid 399 survives as an output id."""
    if not STRICT_FOLD_CHECK:
        return
    survivors = [SOURCE_QID_TO_KEEP] if SOURCE_QID_TO_KEEP in container else []
    if survivors:
        raise SystemExit(
            "\n*** FOLD CHECK FAILED in {} ***\n"
            "  These source qids should not survive: {}\n"
            "  norm_qid is not being applied on every id from this source.\n"
            .format(where, survivors))


def check_config() -> None:
    """Fail loudly on configurations that would otherwise degrade silently."""
    problems = []
    if MAIN_CUTOFF not in CUTOFFS:
        problems.append(
            "MAIN_CUTOFF is {} but CUTOFFS is {}; the reported cutoff is never "
            "computed and every table cell for it would print as '-'."
            .format(MAIN_CUTOFF, CUTOFFS))
    keys = set(all_metric_keys())
    for name, lst in (("SIG_METRICS", SIG_METRICS), ("LATEX_METRICS", LATEX_METRICS)):
        for mk in lst:
            if mk not in keys:
                problems.append(
                    "{} names '{}', which is not computed. Metrics at a cutoff "
                    "exist only for cutoffs listed in CUTOFFS = {}."
                    .format(name, mk, CUTOFFS))
    if TIE_HANDLING not in ("id", "expected"):
        problems.append("TIE_HANDLING must be 'id' or 'expected'.")
    if TIE_BREAK not in ("file", "id"):
        problems.append("TIE_BREAK must be 'file' or 'id'.")
    if QUERY_SET not in ("topics", "per_qrels"):
        problems.append("QUERY_SET must be 'topics' or 'per_qrels'.")
    if DUPLICATE_POLICY not in ("abort", "drop"):
        problems.append("DUPLICATE_POLICY must be 'abort' or 'drop'.")
    if RBP_GAIN_SCALING not in ("auto", "none"):
        problems.append("RBP_GAIN_SCALING must be 'auto' or 'none'.")
    if not 0.0 < RBP_P < 1.0:
        problems.append("RBP_P must lie strictly between 0 and 1.")
    if BINARISE_THRESHOLD < 0.0:
        problems.append("BINARISE_THRESHOLD must not be negative.")
    if QUERY_SET == "topics" and not (TOPICS_PATH and os.path.isfile(TOPICS_PATH)):
        problems.append(
            "QUERY_SET is 'topics' but TOPICS_PATH does not exist: {}"
            .format(TOPICS_PATH))
    if problems:
        raise SystemExit("\n*** CONFIGURATION ERROR ***\n  "
                         + "\n  ".join(problems) + "\n")


# ── loaders ──────────────────────────────────────────────────────────────────

def load_topics(path: str) -> list:
    """
    One qid per line, or TSV with qid in the first column.
    Original 398 is discarded and original 399 is relabelled as final 398.
    """
    qids, seen = [], set()
    n_folded = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = line.split("\t")[0].split()[0]
            qid = select_raw_topic_or_run_qid(raw)
            if qid is None:
                n_folded += 1
                continue
            if qid != norm_qid(raw):
                n_folded += 1
            if qid not in seen:
                seen.add(qid)
                qids.append(qid)
    FOLD_STATS[path] = {"kind": "topics", "folded_lines": n_folded,
                        "merged": 0, "conflicts": 0, "dropped": 0}
    return qids


def load_qrels(path: str) -> tuple:
    """
    qrels line: qid 0 expert_id gain
    Gains may be integers ("1") or floats ("0.235409"); both parse as float.

    Returns (qrels, info) where
        qrels[qid] = {expert_id: gain(float)}
        info       = {"kind": "binary"|"graded", "n_pairs", "n_qids",
                      "min_gain", "max_gain", "n_distinct"}
    """
    qrels = defaultdict(dict)
    n_folded = n_merged = n_conflict = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            raw_qid, eid, gain = parts[0], parts[2], parts[3]
            try:
                g = float(gain)
            except ValueError:
                continue
            if TREC_EVAL_COMPAT:
                g = float(int(g))       # trec_eval parses relevance as an int
            if g <= 0:                      # keep only positive judged gains
                continue

            qid = norm_qid(raw_qid)
            if qid == SOURCE_QID_TO_KEEP:
                raise SystemExit(
                    "qrels {} contains qid 399; regenerate it using the "
                    "strict qrel builder".format(path))

            if eid in qrels[qid]:
                raise SystemExit(
                    "duplicate qrel pair in {}: qid {}, expert {}. "
                    "Merging is disabled.".format(path, qid, eid))
            qrels[qid][eid] = g

    qrels = dict(qrels)
    assert_no_folded(qrels, "qrels " + os.path.basename(path))
    FOLD_STATS[path] = {"kind": "qrels", "folded_lines": n_folded,
                        "merged": n_merged, "conflicts": n_conflict,
                        "dropped": 0}

    values = [g for m in qrels.values() for g in m.values()]
    raw_max = max(values) if values else 0.0

    # Map graded scales onto [0,1] so that RBP is defined.  nDCG is unaffected:
    # dividing every gain by a constant divides DCG and IDCG equally.
    divisor = 1.0
    override = GAIN_MAX_OVERRIDE.get(os.path.basename(path))
    if override is not None:
        divisor = float(override)
    elif RBP_GAIN_SCALING == "auto" and raw_max > 1.0 + 1e-12:
        divisor = raw_max
    if divisor != 1.0:
        for m in qrels.values():
            for eid in list(m):
                m[eid] = m[eid] / divisor
        values = [g for m in qrels.values() for g in m.values()]

    if CHECK_GAIN_RANGE and values and max(values) > 1.0 + 1e-12:
        raise SystemExit(
            "\n*** GAIN RANGE CHECK FAILED for {} ***\n"
            "  Gains run from {:.6f} to {:.6f} after applying a divisor of {:g},\n"
            "  but RBP treats the gain as a degree of satisfaction in [0,1] and\n"
            "  its residual assumes an unjudged expert has gain at most 1.\n"
            "  Set RBP_GAIN_SCALING = \"auto\", or declare the correct top grade\n"
            "  for this file in GAIN_MAX_OVERRIDE.\n"
            .format(os.path.basename(path), min(values), max(values), divisor))

    distinct = set(round(v, 9) for v in values)
    # binary when every positive gain is 1, whether spelled "1" or "1.000000"
    kind = "binary" if distinct and distinct <= {1.0} else "graded"

    info = {
        "kind":       kind,
        "raw_max":    raw_max,
        "divisor":    divisor,
        "n_pairs":    len(values),
        "n_qids":     len(qrels),
        "min_gain":   min(values) if values else 0.0,
        "max_gain":   max(values) if values else 0.0,
        "n_distinct": len(distinct),
    }
    return qrels, info


def load_run(path: str) -> tuple:
    """
    TREC run line: qid Q0 expert_id rank score tag

    Returns (run_flat, run_groups):
        run_flat[qid]   = [expert_id, ...]        one strict order, best-first
        run_groups[qid] = [[expert_id, ...], ...] experts grouped by EQUAL score

    Ranking is by score descending so it does not rely on the rank column being
    correct.  Experts sharing a score form a tie group: the run states no
    preference between them, and any strict order imposed on a group is an
    artefact of the evaluator, not of the system.  run_flat breaks ties by
    expert id (the trec_eval convention) and is used when TIE_HANDLING is "id";
    run_groups preserves the ambiguity and is used when TIE_HANDLING is
    "expected".

    If the file has no score column, order is taken from the file and every
    expert forms its own group - the ambiguity cannot be recovered, which is
    why the tie report flags such runs.
    """
    rows = defaultdict(list)
    n_folded = 0
    with open(path, "r", encoding="utf-8") as f:
        for order, line in enumerate(f):
            parts = line.split()
            if len(parts) < 3:
                continue
            raw_qid, eid = parts[0], parts[2]
            qid = select_raw_topic_or_run_qid(raw_qid)
            if qid is None:
                n_folded += 1
                continue
            was_canonical = (qid == norm_qid(raw_qid))
            if not was_canonical:
                n_folded += 1
            try:
                score = float(parts[4]) if len(parts) >= 5 else None
            except ValueError:
                score = None
            try:
                rank = int(parts[3]) if len(parts) >= 4 else None
            except ValueError:
                rank = None
            rows[qid].append((eid, score, order, was_canonical, rank))

    run_flat = {}
    run_groups = {}
    n_dropped = 0
    n_scoreless = 0
    n_dupes = 0
    for qid, items in rows.items():
        # Only one source query instance entered this final qid. Any duplicate
        # expert is therefore a genuine upstream error, not a fold collision.

        have_scores = all(s is not None for (_, s, _, _, _) in items)
        if have_scores:
            # Primary key is the score.  The secondary key only ever applies to
            # tied scores, where the run states no preference: see TIE_BREAK.
            if TIE_BREAK == "id":
                items.sort(key=lambda x: (-x[1], x[0]))
            else:
                items.sort(key=lambda x: (-x[1], x[2]))     # emitted file order
        else:
            n_scoreless += 1
            # With no score the rank column is the only ordering signal there
            # is; fall back to file order only when rank is unusable too.
            if all(r is not None for (_, _, _, _, r) in items):
                items.sort(key=lambda x: (x[4], x[2]))
            else:
                items.sort(key=lambda x: x[2])

        # An expert must not appear twice in one ranking, or it is credited
        # twice by every measure.
        seen = set()
        deduped = []
        for it in items:
            if it[0] in seen:
                n_dupes += 1
                if DUPLICATE_POLICY == "abort":
                    raise SystemExit(
                        "\n*** DUPLICATE EXPERT in {} ***\n"
                        "  query {}: expert {} appears more than once.\n"
                        "  Every measure would credit it twice.  Fix the run\n"
                        "  generation, or set DUPLICATE_POLICY = 'drop' to keep\n"
                        "  the first occurrence and continue.\n"
                        .format(os.path.basename(path), qid, it[0]))
                continue
            seen.add(it[0])
            deduped.append(it)
        items = deduped

        run_flat[qid] = [eid for (eid, _, _, _, _) in items]

        groups = []
        if have_scores:
            current, current_score = [], None
            for (eid, s, _, _, _) in items:
                if current and abs(s - current_score) > SCORE_TIE_TOL:
                    groups.append(current)
                    current = []
                if not current:
                    current_score = s
                current.append(eid)
            if current:
                groups.append(current)
        else:
            groups = [[eid] for eid in run_flat[qid]]
        run_groups[qid] = groups

    assert_no_folded(run_flat, "run " + os.path.basename(path))
    FOLD_STATS[path] = {"kind": "run", "folded_lines": n_folded,
                        "merged": 0, "conflicts": 0, "dropped": n_dropped}
    TIE_STATS[path] = tie_summary(run_groups, n_scoreless)
    TIE_STATS[path]["duplicates"] = n_dupes
    return run_flat, run_groups


def tie_summary(run_groups: dict, n_scoreless: int) -> dict:
    """Per-run tie statistics, reported before scoring."""
    n_q_tied = 0
    n_groups_tied = 0
    max_group = 1
    n_straddle = 0
    for qid, groups in run_groups.items():
        tied = [g for g in groups if len(g) > 1]
        if tied:
            n_q_tied += 1
            n_groups_tied += len(tied)
            max_group = max(max_group, max(len(g) for g in tied))
        # does a tie group cross the reporting cutoff?
        pos = 0
        for g in groups:
            start, end = pos + 1, pos + len(g)
            pos = end
            if len(g) > 1 and start <= MAIN_CUTOFF < end:
                n_straddle += 1
                break
            if start > MAIN_CUTOFF:
                break
    return {
        "queries":        len(run_groups),
        "queries_tied":   n_q_tied,
        "tie_groups":     n_groups_tied,
        "max_group":      max_group,
        "straddle_k":     n_straddle,
        "scoreless_q":    n_scoreless,
    }


def binarise(gain_map: dict, threshold: float) -> set:
    """The set of experts counted as relevant for the set-based metrics."""
    return set(eid for eid, g in gain_map.items() if g > threshold)


# ── graded metrics ───────────────────────────────────────────────────────────

def dcg(gains, k: int) -> float:
    """DCG with linear gain and 1/log2(rank+1) discount, rank starting at 1."""
    total = 0.0
    for i, g in enumerate(gains[:k], start=1):
        if g:
            total += g / math.log2(i + 1)
    return total


def ndcg_at_k(ranked_ids, gain_map: dict, k: int) -> float:
    if not gain_map:
        return 0.0
    idcg = dcg(sorted(gain_map.values(), reverse=True), k)
    if idcg == 0.0:
        return 0.0
    run_gains = [gain_map.get(eid, 0.0) for eid in ranked_ids[:k]]
    return dcg(run_gains, k) / idcg


def rbp_with_residual(ranked_ids, gain_map: dict, p: float):
    """
    Returns (base, residual).

      base     = (1 - p) * sum over judged   i of gain_i * p^(i-1)
      residual = (1 - p) * sum over unjudged i of         p^(i-1)  +  p^N

    Every unjudged expert has an unknown gain in [0, 1], and the ranking is
    finite, so the true RBP lies in [base, base + residual].
    """
    base = 0.0
    residual = 0.0
    for i, eid in enumerate(ranked_ids):
        w = (1.0 - p) * (p ** i)
        g = gain_map.get(eid)
        if g is None:
            residual += w
        elif g:
            base += w * g
    residual += p ** len(ranked_ids)
    return base, residual


# ── set-based metrics ────────────────────────────────────────────────────────

def average_precision(ranked_ids, rel_set: set, depth: int = 0) -> float:
    """
    AP = (1 / R) * sum over relevant retrieved of precision at that rank,
    where R is the number of relevant experts in the qrels for the query.
    depth = 0 evaluates the full ranking (trec_eval convention).
    Relevant experts never retrieved contribute 0, which is what makes AP a
    recall-sensitive measure.
    """
    R = len(rel_set)
    if R == 0:
        return 0.0
    ranked = ranked_ids[:depth] if depth else ranked_ids
    hits = 0
    total = 0.0
    for i, eid in enumerate(ranked, start=1):
        if eid in rel_set:
            hits += 1
            total += hits / float(i)
    return total / R


def reciprocal_rank(ranked_ids, rel_set: set) -> float:
    for i, eid in enumerate(ranked_ids, start=1):
        if eid in rel_set:
            return 1.0 / i
    return 0.0


def precision_at_k(ranked_ids, rel_set: set, k: int) -> float:
    if k == 0:
        return 0.0
    return sum(1 for eid in ranked_ids[:k] if eid in rel_set) / float(k)


def recall_at_k(ranked_ids, rel_set: set, k: int) -> float:
    """Recall against the JUDGED relevant set, which is an upper bound only."""
    if not rel_set:
        return 0.0
    return sum(1 for eid in ranked_ids[:k] if eid in rel_set) / float(len(rel_set))


def success_at_k(ranked_ids, rel_set: set, k: int) -> float:
    return 1.0 if any(eid in rel_set for eid in ranked_ids[:k]) else 0.0


# ── tie-aware (expected value) metrics ───────────────────────────────────────
# A tie group occupying positions a..b is filled by a uniformly random
# permutation of its members.  By linearity of expectation, the expected gain
# at any position inside the group is the group's MEAN gain, so every
# position-weighted measure has an exact closed form: substitute the group mean
# at each of its positions.  No sampling is involved.

def group_stats(groups, gain_map: dict, rel_set: set):
    """
    For each group, yield (size, mean_gain, unjudged_fraction, n_relevant).
    Unjudged experts contribute gain 0 to the mean, matching trec_eval, but are
    counted separately so RBP's residual can be computed on the same pass.
    """
    out = []
    for g in groups:
        m = len(g)
        total = 0.0
        n_unjudged = 0
        n_rel = 0
        for eid in g:
            gain = gain_map.get(eid)
            if gain is None:
                n_unjudged += 1
            else:
                total += gain
            if eid in rel_set:
                n_rel += 1
        out.append((m, total / m, n_unjudged / float(m), n_rel))
    return out


def ndcg_at_k_expected(groups, gain_map: dict, k: int) -> float:
    if not gain_map:
        return 0.0
    idcg = dcg(sorted(gain_map.values(), reverse=True), k)
    if idcg == 0.0:
        return 0.0
    total = 0.0
    pos = 0
    for (m, mean_gain, _, _) in group_stats(groups, gain_map, set()):
        for _ in range(m):
            pos += 1
            if pos > k:
                return total / idcg
            if mean_gain:
                total += mean_gain / math.log2(pos + 1)
    return total / idcg


def rbp_with_residual_expected(groups, gain_map: dict, p: float):
    """
    Expected RBP base and residual under random tie-breaking.

    No early exit on small weights: an inner break would leave the position
    counter short of the true ranking length, and the tail term p^pos would
    then be computed from the wrong position and overstate the residual.
    """
    base = 0.0
    residual = 0.0
    pos = 0
    for (m, mean_gain, unjudged_frac, _) in group_stats(groups, gain_map, set()):
        for _ in range(m):
            w = (1.0 - p) * (p ** pos)
            pos += 1
            base += w * mean_gain
            residual += w * unjudged_frac
    residual += p ** pos
    return base, residual


def precision_at_k_expected(groups, rel_set: set, k: int) -> float:
    """Expected P@k: each position contributes the relevant fraction of its group."""
    if k == 0:
        return 0.0
    hits = 0.0
    pos = 0
    for g in groups:
        m = len(g)
        frac = sum(1 for eid in g if eid in rel_set) / float(m)
        for _ in range(m):
            pos += 1
            if pos > k:
                return hits / float(k)
            hits += frac
    return hits / float(k)


def recall_at_k_expected(groups, rel_set: set, k: int) -> float:
    if not rel_set:
        return 0.0
    return precision_at_k_expected(groups, rel_set, k) * k / float(len(rel_set))


def success_at_k_expected(groups, rel_set: set, k: int) -> float:
    """
    1 - P(no relevant expert appears in the top k).  A group wholly inside k
    that contains a relevant expert makes success certain; a group straddling k
    contributes the hypergeometric probability of drawing s non-relevant
    experts from m, of which m - r are non-relevant.
    """
    if not rel_set:
        return 0.0
    p_none = 1.0
    pos = 0
    for g in groups:
        m = len(g)
        r = sum(1 for eid in g if eid in rel_set)
        slots = min(m, k - pos)
        if slots <= 0:
            break
        pos += m
        if r == 0:
            continue
        if slots == m:
            return 1.0                       # a relevant expert is certainly in
        # P(none of the s drawn is relevant) = prod_j (m-r-j) / (m-j)
        # computed as a product rather than via factorials, which would be
        # enormous for a tie group spanning hundreds of experts.
        if m - r < slots:
            return 1.0
        for j in range(slots):
            p_none *= (m - r - j) / float(m - j)
    return 1.0 - p_none


def flatten_groups(groups, rel_set: set, pessimistic: bool) -> list:
    """
    Impose a strict order on tie groups that bounds the set-based measures:
    pessimistic puts relevant experts last within each group, optimistic first.
    AP and RR computed on these two orderings bracket every possible outcome.
    """
    flat = []
    for g in groups:
        rel = sorted(eid for eid in g if eid in rel_set)
        non = sorted(eid for eid in g if eid not in rel_set)
        flat.extend(non + rel if pessimistic else rel + non)
    return flat




def evaluate_pair(qrels: dict, run_flat: dict, run_groups: dict,
                  query_ids: list) -> dict:
    """Returns aggregate means plus the per-query arrays needed for bootstrap."""
    keys = all_metric_keys()
    sums = dict((k, 0.0) for k in keys)
    per_query = []
    n_missing_run = 0
    n_unjudged_q = 0
    expected = (TIE_HANDLING == "expected")

    for qid in query_ids:
        gain_map = qrels.get(qid, {})
        ranked = run_flat.get(qid, [])
        groups = run_groups.get(qid, [])
        rel_set = binarise(gain_map, BINARISE_THRESHOLD)

        if not ranked:
            n_missing_run += 1
        if not gain_map:
            n_unjudged_q += 1

        row = {"qid": qid}

        if expected:
            for k in CUTOFFS:
                row["ndcg@{}".format(k)] = ndcg_at_k_expected(groups, gain_map, k)
                row["p@{}".format(k)]    = precision_at_k_expected(groups, rel_set, k)
                row["r@{}".format(k)]    = recall_at_k_expected(groups, rel_set, k)
                row["succ@{}".format(k)] = success_at_k_expected(groups, rel_set, k)
            base, res = rbp_with_residual_expected(groups, gain_map, RBP_P)
            pess = flatten_groups(groups, rel_set, pessimistic=True)
            opt  = flatten_groups(groups, rel_set, pessimistic=False)
            row["map"] = average_precision(pess, rel_set, AP_DEPTH)
            row["mrr"] = reciprocal_rank(pess, rel_set)
            row["map_opt"] = average_precision(opt, rel_set, AP_DEPTH)
            row["mrr_opt"] = reciprocal_rank(opt, rel_set)
        else:
            for k in CUTOFFS:
                row["ndcg@{}".format(k)] = ndcg_at_k(ranked, gain_map, k)
                row["p@{}".format(k)]    = precision_at_k(ranked, rel_set, k)
                row["r@{}".format(k)]    = recall_at_k(ranked, rel_set, k)
                row["succ@{}".format(k)] = success_at_k(ranked, rel_set, k)
            base, res = rbp_with_residual(ranked, gain_map, RBP_P)
            row["map"] = average_precision(ranked, rel_set, AP_DEPTH)
            row["mrr"] = reciprocal_rank(ranked, rel_set)
            row["map_opt"] = row["map"]
            row["mrr_opt"] = row["mrr"]

        row["rbp"] = base
        row["rbp_res"] = res

        for k in keys:
            sums[k] += row[k]
        per_query.append(row)

    n = max(len(query_ids), 1)
    means = dict((k, s / n) for k, s in sums.items())
    means["_n_queries"] = len(query_ids)
    means["_n_missing_run"] = n_missing_run
    means["_n_unjudged_q"] = n_unjudged_q
    return {"means": means, "per_query": per_query}


# ── paired bootstrap ─────────────────────────────────────────────────────────

def paired_bootstrap(a, b, samples: int, seed: int) -> float:
    """
    Two-sided p-value for the mean paired difference a - b under the null that
    the difference is zero, by resampling the per-query differences.
    """
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return 1.0
    observed = sum(diffs) / n
    if observed == 0.0:
        return 1.0
    centred = [d - observed for d in diffs]
    rng = random.Random(seed)
    count = 0
    for _ in range(samples):
        total = 0.0
        for _ in range(n):
            total += centred[rng.randrange(n)]
        if abs(total / n) >= abs(observed):
            count += 1
    return (count + 1) / float(samples + 1)


# ── discovery helpers ────────────────────────────────────────────────────────

def discover(pattern_list, strip_prefix="", strip_suffix="") -> OrderedDict:
    found = OrderedDict()
    for pattern in pattern_list:
        for path in sorted(glob.glob(pattern)):
            label = os.path.basename(path)
            if strip_suffix and label.endswith(strip_suffix):
                label = label[: -len(strip_suffix)]
            if strip_prefix and label.startswith(strip_prefix):
                label = label[len(strip_prefix):]
            found[label] = path
    return found


def keep_existing(mapping: OrderedDict, kind: str) -> OrderedDict:
    out = OrderedDict()
    for label, path in mapping.items():
        if os.path.isfile(path):
            out[label] = path
        else:
            print("  [warn] {} not found, skipping: {}".format(kind, path))
    return out


# ── output writers ───────────────────────────────────────────────────────────

def print_matrix(results, run_labels, qrels_labels, metric: str) -> None:
    width = max([len(r) for r in run_labels] + [10])
    print("\n" + "=" * 78)
    print("{}   (mean over the fixed query set)".format(metric_label(metric)))
    print("=" * 78)
    header = "{:<{w}}".format("system", w=width) + "".join(
        "{:>20}".format(q[-19:]) for q in qrels_labels)
    print(header)
    print("-" * len(header))
    for r in run_labels:
        line = "{:<{w}}".format(r, w=width)
        for q in qrels_labels:
            v = results[(r, q)]["means"].get(metric)
            line += "{:>20.4f}".format(v) if v is not None else "{:>20}".format("-")
        print(line)


def write_tsv(results, run_labels, qrels_labels, qrels_info, path: str) -> None:
    metrics = all_metric_keys()
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(["run", "qrels", "qrels_kind"] + metrics
                          + ["rbp_upper", "n_queries", "n_missing_run",
                             "n_unjudged_q"]) + "\n")
        for r in run_labels:
            for q in qrels_labels:
                m = results[(r, q)]["means"]
                vals = ["{:.6f}".format(m[k]) for k in metrics]
                vals.append("{:.6f}".format(m["rbp"] + m["rbp_res"]))
                vals.append(str(m["_n_queries"]))
                vals.append(str(m["_n_missing_run"]))
                vals.append(str(m["_n_unjudged_q"]))
                f.write("\t".join([r, q, qrels_info[q]["kind"]] + vals) + "\n")


def write_per_query(results, run_labels, qrels_labels, out_dir: str) -> None:
    pq_dir = os.path.join(out_dir, "per_query")
    os.makedirs(pq_dir, exist_ok=True)
    cols = ["qid"] + all_metric_keys()

    def slug(s):
        return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")

    for r in run_labels:
        for q in qrels_labels:
            path = os.path.join(pq_dir, "{}__{}.tsv".format(slug(r), slug(q)))
            with open(path, "w", encoding="utf-8") as f:
                f.write("\t".join(cols) + "\n")
                for row in results[(r, q)]["per_query"]:
                    f.write("\t".join(
                        str(row[c]) if c == "qid" else "{:.6f}".format(row[c])
                        for c in cols) + "\n")


def fmt_cell(metric: str, means: dict, mark: str) -> str:
    if metric == "rbp":
        # "(+r)" rather than "+-r": the residual is an uncertainty interval from
        # unjudged experts, not a standard deviation or a confidence interval,
        # and "+-" is routinely misread as the latter.
        return "{:.4f}\\,(+{:.3f}){}".format(means["rbp"], means["rbp_res"], mark)
    return "{:.4f}{}".format(means[metric], mark)


def write_latex(results, run_labels, qrels_labels, metrics, sig, path: str) -> None:
    """Booktabs table: grouped columns per qrels variant."""
    nmet = len(metrics)
    lines = []
    lines.append("% generated by eval_all.py")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\begin{tabular}{l" + ("r" * nmet) * len(qrels_labels) + "}")
    lines.append("\\toprule")

    head = "\\textbf{System}"
    for q in qrels_labels:
        head += " & \\multicolumn{%d}{c}{\\textbf{%s}}" % (
            nmet, q.replace("_", "\\_").replace("/", " / "))
    lines.append(head + " \\\\")

    lines.append(" ".join(
        "\\cmidrule(lr){%d-%d}" % (2 + nmet * i, 1 + nmet * (i + 1))
        for i in range(len(qrels_labels))))

    sub = ""
    for _ in qrels_labels:
        for m in metrics:
            sub += " & " + metric_label(m)
    lines.append(sub + " \\\\")
    lines.append("\\midrule")

    for r in run_labels:
        row = r.replace("_", "\\_")
        for q in qrels_labels:
            means = results[(r, q)]["means"]
            for m in metrics:
                mark = sig.get((r, q, m), "")
                row += " & " + fmt_cell(m, means, mark)
        lines.append(row + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    caption = ("Effectiveness under binary and graded qrels. "
               "RBP is at $p=%.1f$ and is reported as a lower bound with its "
               "residual in parentheses: the true value lies in "
               "$[\\text{lower}, \\text{lower}+\\text{residual}]$, the residual "
               "being the weight carried by unjudged experts and by the unseen "
               "tail, not a statistical error. "
               "Set-based measures binarise the qrels at a gain above %.2f, "
               "so they are insensitive to the weighting scheme by construction. "
               "R@$k$ is recall against the judged set only."
               % (RBP_P, BINARISE_THRESHOLD))
    if RUN_SIGNIFICANCE:
        caption += (" Daggers mark a significant difference from %s "
                    "(paired bootstrap, $p<%.2f$)."
                    % (BASELINE_RUN.replace("_", "\\_"), SIG_LEVEL))
    lines.append("\\caption{%s}" % caption)
    lines.append("\\label{tab:graded-binary}")
    lines.append("\\end{table*}")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ── entry point ──────────────────────────────────────────────────────────────

def main():
    global QRELS, RUNS, TIE_HANDLING, TIE_BREAK, QUERY_SET
    global RBP_GAIN_SCALING, CHECK_GAIN_RANGE, DUPLICATE_POLICY

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    check_config()

    if LEGACY_MODE:
        QUERY_SET = "per_qrels"
        TIE_HANDLING = "id"
        TIE_BREAK = "id"
        RBP_GAIN_SCALING = "none"
        CHECK_GAIN_RANGE = False
        DUPLICATE_POLICY = "drop"
        print("=" * 78)
        print("LEGACY_MODE is ON: reproducing eval_continuous.py.")
        print("  per-qrels query denominator; strict duplicate-query selection")
        print("  id, no gain scaling, duplicates dropped rather than rejected.")
        print("  RBP base should match the existing numbers; the residual is new.")
        print("=" * 78)

    if TREC_EVAL_COMPAT:
        TIE_HANDLING = "id"
        TIE_BREAK = "id"
        print("=" * 78)
        print("TREC_EVAL_COMPAT is ON: gains floored to integers, ties broken "
              "by id.\nThese numbers are for validation against trec_eval -c, "
              "not for the paper.")
        print("=" * 78)

    if AUTO_DISCOVER_QRELS:
        QRELS = discover([os.path.join(QRELS_DIR, "qrels_*.txt")],
                         strip_prefix="qrels_", strip_suffix=".txt")
    if AUTO_DISCOVER_RUNS:
        # Deduplicate by PATH, not by label: a file already listed explicitly
        # keeps its paper label and must not reappear under a filename-derived
        # one, or the same run is evaluated twice as if it were two systems.
        known = set(os.path.abspath(p) for p in RUNS.values())
        for label, path in discover(RUN_GLOBS, strip_prefix="res.",
                                    strip_suffix=".txt").items():
            if os.path.abspath(path) in known:
                continue
            RUNS[label] = path
            known.add(os.path.abspath(path))

    print("Checking inputs ...")
    QRELS = keep_existing(QRELS, "qrels")
    RUNS  = keep_existing(RUNS, "run")
    if not QRELS or not RUNS:
        raise SystemExit("Nothing to evaluate: no qrels or no runs found.")

    loaded_qrels = OrderedDict()
    qrels_info   = OrderedDict()
    for lbl, p in QRELS.items():
        q, info = load_qrels(p)
        loaded_qrels[lbl] = q
        qrels_info[lbl] = info

    # ── query set ────────────────────────────────────────────────────────────
    if TOPICS_PATH and os.path.isfile(TOPICS_PATH):
        query_ids = load_topics(TOPICS_PATH)
        print("\nQuery set: {:,} qids from {}".format(
            len(query_ids), os.path.basename(TOPICS_PATH)))
    else:
        union = set()
        for q in loaded_qrels.values():
            union |= set(q.keys())
        query_ids = sorted(union, key=lambda q: int(q) if q.isdigit() else q)
        print("\n[warn] TOPICS_PATH not found; using the union of qrels qids "
              "({:,}).".format(len(query_ids)))

    qset = set(query_ids)

    print("\nqrels inventory:")
    print("  {:<26} {:<8} {:>7} {:>8} {:>9} {:>8} {:>8} {:>6} {:>6}".format(
        "label", "kind", "qids", "pairs", "distinct",
        "raw max", "divisor", "miss", "extra"))
    print("  " + "-" * 96)
    pair_sets = {}
    for lbl, q in loaded_qrels.items():
        info = qrels_info[lbl]
        have = set(q.keys())
        pair_sets[lbl] = set(
            (qid, eid) for qid, m in q.items()
            for eid, g in m.items() if g > BINARISE_THRESHOLD)
        print("  {:<26} {:<8} {:>7,} {:>8,} {:>9,} {:>8.3f} {:>8.3f} {:>6,} {:>6,}".format(
            lbl, info["kind"], info["n_qids"], info["n_pairs"],
            info["n_distinct"], info["raw_max"], info["divisor"],
            len(qset - have), len(have - qset)))

    scaled = [(l, qrels_info[l]) for l in loaded_qrels
              if qrels_info[l]["divisor"] != 1.0]
    if scaled:
        print("\n  note: gains were divided onto [0,1] so that RBP is defined:")
        for l, i in scaled:
            print("        {:<26} grades 1..{:g} -> divided by {:g}".format(
                l, i["raw_max"], i["divisor"]))
        print("        nDCG is unchanged by this: DCG and IDCG scale together.")
        print("        Declare the top grade in GAIN_MAX_OVERRIDE if a file's")
        print("        highest grade might not occur in the judgements.")

    # ── do the qrels share a relevant set?  If so, set metrics will tie. ──────
    labels = list(loaded_qrels.keys())
    if len(labels) > 1:
        ref = labels[0]
        identical = [l for l in labels[1:] if pair_sets[l] == pair_sets[ref]]
        differing = [l for l in labels[1:] if pair_sets[l] != pair_sets[ref]]
        if identical:
            print("\n  note: after binarising at {:.2f}, these qrels have the "
                  "same relevant set as '{}':".format(BINARISE_THRESHOLD, ref))
            for l in identical:
                print("        {}".format(l))
            print("        MAP / MRR / P@k / R@k will be identical across them;")
            print("        only nDCG and RBP respond to the weighting scheme.")
        if differing:
            print("\n  note: these qrels have a DIFFERENT relevant set from "
                  "'{}':".format(ref))
            for l in differing:
                d = pair_sets[ref] - pair_sets[l]
                e = pair_sets[l] - pair_sets[ref]
                print("        {:<26} missing {:>6,}   extra {:>6,}".format(
                    l, len(d), len(e)))
            print("        Set metrics will differ for these; check whether a")
            print("        weight floor is dropping judged pairs.")

    loaded_runs = OrderedDict()
    loaded_groups = OrderedDict()
    print("\nrun coverage:")
    for lbl, p in RUNS.items():
        flat, groups = load_run(p)
        loaded_runs[lbl] = flat
        loaded_groups[lbl] = groups
        depths = [len(v) for v in flat.values()] or [0]
        print("  {:<26} qids {:>5,}   mean depth {:>7.1f}   min depth {:>5,}".format(
            lbl, len(flat), sum(depths) / float(len(depths)), min(depths)))

    # ── tie report ───────────────────────────────────────────────────────────
    print("\nscore ties (TIE_HANDLING = '{}'):".format(TIE_HANDLING))
    print("  {:<26} {:>10} {:>11} {:>10} {:>12} {:>10} {:>7}".format(
        "run", "qs w/ ties", "tie groups", "max group",
        "straddle@{}".format(MAIN_CUTOFF), "no scores", "dupes"))
    print("  " + "-" * 92)
    any_straddle = 0
    for lbl, p in RUNS.items():
        t = TIE_STATS.get(p)
        if not t:
            continue
        any_straddle += t["straddle_k"]
        print("  {:<26} {:>10,} {:>11,} {:>10,} {:>12,} {:>10,} {:>7,}".format(
            lbl, t["queries_tied"], t["tie_groups"], t["max_group"],
            t["straddle_k"], t["scoreless_q"], t.get("duplicates", 0)))
    if any_straddle == 0:
        print("  No tie group crosses rank {}; tie handling cannot change any "
              "reported number.".format(MAIN_CUTOFF))
    else:
        print("  {:,} query-run pairs have a tie group crossing rank {}. Under "
              "'id' these\n  would be resolved by alphabetical AUT order, which "
              "is arbitrary.".format(any_straddle, MAIN_CUTOFF))

    # ── duplicate-query selection report ────────────────────────────────────
    assert_no_folded(set(query_ids), "the canonical query set")
    active = [(p, s) for p, s in FOLD_STATS.items()
              if s["folded_lines"] or s["merged"] or s["dropped"]]
    print("\nduplicate-query policy: discard source {}; keep source {} as "
          "final {} (no merging)".format(
              SOURCE_QID_TO_DROP, SOURCE_QID_TO_KEEP,
              FINAL_CANONICAL_QID))
    if not active:
        print("  no source-selection actions were needed in loaded files.")
    else:
        print("  {:<44} {:<7} {:>7} {:>7} {:>9} {:>8}".format(
            "source", "kind", "folded", "merged", "conflicts", "dropped"))
        print("  " + "-" * 86)
        for p, s in active:
            print("  {:<44} {:<7} {:>7,} {:>7,} {:>9,} {:>8,}".format(
                os.path.basename(p)[-44:], s["kind"], s["folded_lines"],
                s["merged"], s["conflicts"], s["dropped"]))
        conflicts = sum(s["conflicts"] for _, s in active)
        dropped = sum(s["dropped"] for _, s in active)
        if conflicts:
            raise AssertionError(
                "qrel conflicts occurred even though merging is disabled")
        if dropped:
            print("  NOTE: {:,} duplicate rows were dropped according to the "
                  "configured duplicate policy.".format(dropped))

    # ── evaluate the cross-product ───────────────────────────────────────────
    print("\nEvaluating {} runs x {} qrels = {} combinations ...".format(
        len(loaded_runs), len(loaded_qrels), len(loaded_runs) * len(loaded_qrels)))

    if QUERY_SET == "per_qrels":
        qids_for = dict(
            (lbl, sorted(q.keys(), key=lambda x: int(x) if x.isdigit() else x))
            for lbl, q in loaded_qrels.items())
        sizes = set(len(v) for v in qids_for.values())
        print("  denominator: each qrels file's own query set, sizes {}".format(
            sorted(sizes)))
        if len(sizes) > 1:
            print("  WARNING: coverage differs between qrels, so the columns of")
            print("           the results table are NOT comparable with each")
            print("           other.  Use QUERY_SET = 'topics' for the paper.")
    else:
        qids_for = dict((lbl, query_ids) for lbl in loaded_qrels)

    results = {}
    for r_lbl in loaded_runs:
        for q_lbl, qrels in loaded_qrels.items():
            results[(r_lbl, q_lbl)] = evaluate_pair(
                qrels, loaded_runs[r_lbl], loaded_groups[r_lbl],
                qids_for[q_lbl])

    run_labels   = list(loaded_runs.keys())
    qrels_labels = list(loaded_qrels.keys())

    for metric in ["ndcg@{}".format(MAIN_CUTOFF), "rbp", "rbp_res",
                   "map", "mrr", "p@{}".format(MAIN_CUTOFF),
                   "r@{}".format(MAIN_CUTOFF)]:
        print_matrix(results, run_labels, qrels_labels, metric)

    # ── significance ─────────────────────────────────────────────────────────
    sig = {}
    if RUN_SIGNIFICANCE:
        if BASELINE_RUN not in run_labels:
            print("\n[warn] BASELINE_RUN '{}' is not among the runs; "
                  "skipping significance.".format(BASELINE_RUN))
        else:
            print("\n" + "=" * 78)
            print("Paired bootstrap vs {}  ({:,} samples)".format(
                BASELINE_RUN, BOOTSTRAP_SAMPLES))
            print("=" * 78)
            for q_lbl in qrels_labels:
                base_pq = results[(BASELINE_RUN, q_lbl)]["per_query"]
                for r_lbl in run_labels:
                    if r_lbl == BASELINE_RUN:
                        continue
                    this_pq = results[(r_lbl, q_lbl)]["per_query"]
                    for metric in SIG_METRICS:
                        if not this_pq or metric not in this_pq[0]:
                            continue
                        a = [row[metric] for row in this_pq]
                        b = [row[metric] for row in base_pq]
                        p = paired_bootstrap(a, b, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED)
                        if p < SIG_LEVEL:
                            sig[(r_lbl, q_lbl, metric)] = "$^{\\dagger}$"
                        print("  {:<26} {:<24} {:<8} p = {:.4f}{}".format(
                            r_lbl, q_lbl, metric, p,
                            "  *" if p < SIG_LEVEL else ""))

    # ── write outputs ────────────────────────────────────────────────────────
    tsv_path = os.path.join(OUTPUT_DIR, "results_all.tsv")
    write_tsv(results, run_labels, qrels_labels, qrels_info, tsv_path)

    tex_qrels = [q for q in LATEX_QRELS if q in qrels_labels] or qrels_labels
    tex_metrics = [m for m in LATEX_METRICS if m in all_metric_keys()]
    tex_path = os.path.join(OUTPUT_DIR, "results_table.tex")
    write_latex(results, run_labels, tex_qrels, tex_metrics, sig, tex_path)

    if WRITE_PER_QUERY:
        write_per_query(results, run_labels, qrels_labels, OUTPUT_DIR)

    print("\n" + "-" * 78)
    print("results matrix -> {}".format(tsv_path))
    print("LaTeX table    -> {}".format(tex_path))
    if WRITE_PER_QUERY:
        print("per-query      -> {}".format(os.path.join(OUTPUT_DIR, "per_query")))


if __name__ == "__main__":
    main()
