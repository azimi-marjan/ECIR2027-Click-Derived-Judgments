from __future__ import annotations

import csv
import itertools
import math
import os
import sys
from collections import OrderedDict
from statistics import NormalDist


OUT_DIR = "data/EF_System/figs"
METRIC_NAME = "NDCG@10"
SCORE_FIELD = "ndcg@10"

# No absolute path in the source: the code is being released, and a hard-coded
# home directory would carry a username and institution into the repository.
PER_QUERY_DIR = "data/EF_System/eval_out/per_query"

SYSTEMS = ["BM25", "ColBERTv2", "BGE-M3", "SBERT", "SPECTER2"]

CAPTURE_NAMES = {"1": "Sep 2025", "2": "Feb 2026", "3": "Aug 2026", "-": "-"}

FILE_PREFIX = {
    "BM25": "bm25_best",
    "ColBERTv2": "colbert_best",
    "BGE-M3": "bgem3_best",
    "SBERT": "sbert_best",
    "SPECTER2": "specter_best",
}

# label, mechanism, capture, unranked policy, session rule,
# candidate file suffixes (first that exists is used)
SPECS = [
    ("Binary", "binary", "-", "-", "-",
     ["binary"]),
    ("Log-continuous", "log-continuous", "-", "-", "-",
     ["log_continuous"]),

    ("IPS: weight-1 (C1)", "IPS", "1", "keep", "-",
     ["IPS_w1_c1"]),
    ("IPS: weight-1 (C2)", "IPS", "2", "keep", "-",
     ["IPS_w1_c2", "IPS_w2_c2"]),
    ("IPS: weight-1 (C3)", "IPS", "3", "keep", "-",
     ["IPS_w1_c3", "IPS_w3_c3"]),

    ("IPS: deepest+1 (C1)", "IPS", "1", "rank below deepest", "-",
     ["IPS_deepest_plus_one_c1"]),
    ("IPS: deepest+1 (C2)", "IPS", "2", "rank below deepest", "-",
     ["IPS_deepest_plus_one_c2"]),
    ("IPS: deepest+1 (C3)", "IPS", "3", "rank below deepest", "-",
     ["IPS_deepest_plus_one_c3"]),

    ("IPS: exclude unranked (C1)", "IPS", "1", "drop", "-",
     ["IPS_drop_c1"]),
    ("IPS: exclude unranked (C2)", "IPS", "2", "drop", "-",
     ["IPS_drop_c2"]),
    ("IPS: exclude unranked (C3)", "IPS", "3", "drop", "-",
     ["IPS_drop_c3"]),

    ("Preference: time (C1)", "preference", "1", "keep", "time",
     ["Preference_c1"]),
    ("Preference: time (C2)", "preference", "2", "keep", "time",
     ["Preference_c2"]),
    ("Preference: time (C3)", "preference", "3", "keep", "time",
     ["Preference_c3"]),

    ("Preference: time+lex (C1)", "preference", "1", "keep", "time+lexical",
     ["Preference_timelex_c1"]),
    ("Preference: time+lex (C2)", "preference", "2", "keep", "time+lexical",
     ["Preference_timelex_c2"]),
    ("Preference: time+lex (C3)", "preference", "3", "keep", "time+lexical",
     ["Preference_timelex_c3"]),

    ("Preference: time, exclude unranked (C1)", "preference", "1", "drop", "time",
     ["Preference_norank_c1"]),
    ("Preference: time, exclude unranked (C2)", "preference", "2", "drop", "time",
     ["Preference_norank_c2"]),
    ("Preference: time, exclude unranked (C3)", "preference", "3", "drop", "time",
     ["Preference_norank_c3"]),
]

if len(SPECS) != 20:
    raise RuntimeError("Expected exactly 20 configurations, found {}".format(len(SPECS)))

# Published means, used only to cross-check what is recomputed from the
# per-query files.  A disagreement means the wrong file was loaded.
PUBLISHED = {
    "Binary": [0.3536, 0.3338, 0.2933, 0.2896, 0.2803],
    "Log-continuous": [0.3066, 0.2853, 0.2508, 0.2448, 0.2369],
    "IPS: weight-1 (C1)": [0.1723, 0.1604, 0.1423, 0.1356, 0.1355],
    "IPS: weight-1 (C2)": [0.1726, 0.1600, 0.1436, 0.1363, 0.1364],
    "IPS: weight-1 (C3)": [0.1598, 0.1473, 0.1334, 0.1254, 0.1289],
    "IPS: deepest+1 (C1)": [0.1420, 0.1324, 0.1180, 0.1142, 0.1155],
    "IPS: deepest+1 (C2)": [0.1414, 0.1309, 0.1159, 0.1120, 0.1129],
    "IPS: deepest+1 (C3)": [0.1439, 0.1331, 0.1186, 0.1125, 0.1170],
    "IPS: exclude unranked (C1)": [0.1708, 0.1588, 0.1409, 0.1341, 0.1344],
    "IPS: exclude unranked (C2)": [0.1713, 0.1590, 0.1428, 0.1346, 0.1352],
    "IPS: exclude unranked (C3)": [0.1557, 0.1430, 0.1300, 0.1214, 0.1233],
    "Preference: time (C1)": [0.2930, 0.2762, 0.2447, 0.2390, 0.2351],
    "Preference: time (C2)": [0.2935, 0.2758, 0.2446, 0.2382, 0.2354],
    "Preference: time (C3)": [0.2933, 0.2739, 0.2420, 0.2346, 0.2335],
    "Preference: time+lex (C1)": [0.2916, 0.2744, 0.2433, 0.2379, 0.2341],
    "Preference: time+lex (C2)": [0.2920, 0.2743, 0.2434, 0.2374, 0.2346],
    "Preference: time+lex (C3)": [0.2919, 0.2723, 0.2409, 0.2335, 0.2327],
    "Preference: time, exclude unranked (C1)": [0.2818, 0.2618, 0.2313, 0.2240, 0.2192],
    "Preference: time, exclude unranked (C2)": [0.2792, 0.2578, 0.2280, 0.2199, 0.2168],
    "Preference: time, exclude unranked (C3)": [0.2726, 0.2509, 0.2204, 0.2125, 0.2080],
}

FACTORS = ("mechanism", "capture", "unranked", "session")

LW = 26          # label column width in the text reports


# ── statistics, implemented here so the script has no hard dependency ──────

def ranks_desc(values):
    """Rank by descending score; ties share a mid-rank."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while (j + 1 < len(order)
               and values[order[j + 1]] == values[order[i]]):
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = mid
        i = j + 1
    return out


def kendall_tau_b(x, y):
    """Tau-b, which reduces to tau-a when there are no ties."""
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                tx += 1
                ty += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    n0 = n * (n - 1) / 2.0
    denom = math.sqrt((n0 - tx) * (n0 - ty))
    return (conc - disc) / denom if denom else float("nan")


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def spearman(x, y):
    return pearson(ranks_desc(x), ranks_desc(y))


def tau_ladder(n_systems):
    """The only values tau can take with n_systems and no ties."""
    pairs = n_systems * (n_systems - 1) // 2
    return [(k, 1.0 - 2.0 * k / pairs) for k in range(pairs + 1)]


def mean_ci(values, conf=0.95):
    """Mean, half-width of the CI on that mean, and sample size.

    The normal quantile is used rather than Student's t: with several
    hundred queries the two agree to three decimals, and the script keeps
    its standard-library-only dependency.  Below 30 observations the
    half-width is returned as nan rather than silently understated.
    """
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(values) / float(n)
    if n < 30:
        return m, float("nan"), n
    var = sum((v - m) ** 2 for v in values) / float(n - 1)
    z = NormalDist().inv_cdf(0.5 + conf / 2.0)
    return m, z * math.sqrt(var / n), n


# ── configurations ──────────────────────────────────────────────────────────

class Config(object):
    def __init__(self, label, mechanism, capture, unranked, session, scores,
                 n_queries=None):
        self.label = label
        self.mechanism = mechanism
        self.capture = capture
        self.unranked = unranked
        self.session = session
        self.scores = list(scores)
        self.n_queries = n_queries

    def factors(self):
        return {"mechanism": self.mechanism, "capture": self.capture,
                "unranked": self.unranked, "session": self.session}

    def tick(self):
        """Compact two-line form for the crowded horizontal axis."""
        if " (C" in self.label:
            return self.label.replace(" (C", "\n(C")
        return self.label

    def short(self):
        """Compact two-line display label; internal configuration names are unchanged."""
        label = self.label

        # Base configurations.
        if label == "Binary":
            return "Binary"
        if label == "Log-continuous":
            return "Log-cont."

        # Extract capture and put it on a genuine second line.
        capture = ""
        for c in ("C1", "C2", "C3"):
            suffix = " ({})".format(c)
            if label.endswith(suffix):
                capture = c
                label = label[:-len(suffix)]
                break

        # Compact display-only terminology.
        replacements = [
            ("Preference: time, exclude unranked", "Pref excl."),
            ("Preference: time+lexical", "Pref +lex"),
            ("Preference: time+lex", "Pref +lex"),
            ("Preference: time", "Pref time"),
            ("IPS: exclude unranked", "IPS excl."),
            ("IPS: weight-1", "IPS w=1"),
            ("IPS: deepest+1", "IPS d+1"),
        ]
        for old, new in replacements:
            label = label.replace(old, new)

        return "{}\n{}".format(label, capture) if capture else label
    def axis_label(self):
        """One-line compact label used on the staggered horizontal x-axis."""
        label = self.label

        if label == "Binary":
            return "Binary"
        if label == "Log-continuous":
            return "Log-cont."

        capture = ""
        for c in ("C1", "C2", "C3"):
            suffix = " ({})".format(c)
            if label.endswith(suffix):
                capture = c
                label = label[:-len(suffix)]
                break

        replacements = [
            ("Preference: time, exclude unranked", "Pref excl."),
            ("Preference: time+lexical", "Pref +lex"),
            ("Preference: time+lex", "Pref +lex"),
            ("Preference: time", "Pref time"),
            ("IPS: exclude unranked", "IPS excl."),
            ("IPS: weight-1", "IPS w=1"),
            ("IPS: deepest+1", "IPS d+1"),
        ]
        for old, new in replacements:
            label = label.replace(old, new)

        return "{} {}".format(label, capture).strip()

    def describe(self):
        bits = [self.mechanism]
        if self.unranked != "-":
            bits.append("unranked clicks: {}".format(self.unranked))
        if self.capture != "-":
            bits.append("capture {}".format(CAPTURE_NAMES[self.capture]))
        if self.session != "-":
            bits.append("sessions: {}".format(self.session))
        return "; ".join(bits)

    def ordering(self):
        return [SYSTEMS[i] for i in
                sorted(range(len(SYSTEMS)), key=lambda k: -self.scores[k])]

    def __repr__(self):
        return "Config({})".format(self.label)


def _resolve(directory, prefix, candidates):
    for suffix in candidates:
        path = os.path.join(directory, "{}__{}.tsv".format(prefix, suffix))
        if os.path.isfile(path):
            return path
    return None


def load_per_query_directory(directory):
    """Load every configuration in SPECS from per-query TSV files."""
    per_query = {}
    configs = []
    query_sets = {}

    for label, mechanism, capture, unranked, session, suffixes in SPECS:
        means = []
        qids_here = None
        for si, system in enumerate(SYSTEMS):
            path = _resolve(directory, FILE_PREFIX[system], suffixes)
            if path is None:
                tried = ", ".join(
                    "{}__{}.tsv".format(FILE_PREFIX[system], s)
                    for s in suffixes)
                sys.exit("No per-query file for {} / {}.\n"
                         "  looked in : {}\n  tried     : {}".format(
                             label, system, directory, tried))
            values, qids = [], []
            with open(path, "r", encoding="utf-8") as f:
                rdr = csv.DictReader(f, delimiter="\t")
                fields = set(rdr.fieldnames or [])
                if "qid" not in fields or SCORE_FIELD not in fields:
                    sys.exit("{} must contain qid and {}".format(
                        path, SCORE_FIELD))
                for row in rdr:
                    qids.append(str(row["qid"]).strip())
                    values.append(float(row[SCORE_FIELD]))
            if not values:
                sys.exit("No query scores found in {}".format(path))

            # Within one configuration every system must be scored on the
            # same queries, or the means are not comparable.
            if qids_here is None:
                qids_here = qids
            elif qids != qids_here:
                sys.exit("Query IDs differ between systems within {}: "
                         "{} has {} queries, earlier systems had {}".format(
                             label, system, len(qids), len(qids_here)))

            per_query[(label, system)] = values
            means.append(sum(values) / float(len(values)))

        query_sets[label] = qids_here
        configs.append(Config(label, mechanism, capture, unranked, session,
                              means, n_queries=len(qids_here)))

    if len(configs) != len(SPECS):
        sys.exit("Expected {} configurations, built {}".format(
            len(SPECS), len(configs)))

    # Across configurations the query set may legitimately differ -- dropping
    # unranked clicks can leave a query with no judgments at all -- but the
    # reader should be told, because means over different universes are not
    # on a common scale.
    sizes = sorted({len(v) for v in query_sets.values()})
    if len(sizes) > 1:
        print("note: configurations do not all cover the same number of "
              "queries ({}).  Absolute scores are not comparable across "
              "configurations; the induced system order is.".format(
                  ", ".join(str(s) for s in sizes)))
        for label, qids in query_sets.items():
            if len(qids) != sizes[-1]:
                print("      {:<26} {} queries".format(label, len(qids)))

    print("loaded {} configurations x {} systems from {}".format(
        len(configs), len(SYSTEMS), directory))
    return configs, per_query


def check_against_published(configs, A):
    """Catch a wrong file being loaded under the right label."""
    bad = []
    for c in configs:
        pub = PUBLISHED.get(c.label)
        if pub is None:
            continue
        for si, system in enumerate(SYSTEMS):
            if abs(c.scores[si] - pub[si]) > 5e-4:
                bad.append((c.label, system, c.scores[si], pub[si]))
    A("CROSS-CHECK AGAINST PUBLISHED MEANS")
    A("=" * 78)
    if not bad:
        A("  every recomputed mean agrees with the published table "
          "to within 0.0005")
    else:
        A("  {} DISAGREEMENT(S) -- check the file naming:".format(len(bad)))
        for label, system, got, want in bad:
            A("    {:<26} {:<10} recomputed {:.4f}  published {:.4f}".format(
                label, system, got, want))
    A("")
    return bad


def differing_factors(a, b):
    fa, fb = a.factors(), b.factors()
    return [k for k in FACTORS if fa[k] != fb[k]]


# ── reports ─────────────────────────────────────────────────────────────────

def report_legend(configs, A):
    A("THE CONFIGURATIONS")
    A("=" * 78)
    A("  {:<4}{:<26}{:<8}{}".format("#", "label", "queries", "meaning"))
    for i, c in enumerate(configs, 1):
        A("  {:<4}{:<26}{:<8}{}".format(
            i, c.label, c.n_queries if c.n_queries else "-", c.describe()))
    A("")
    A("  'keep'   retains a clicked expert with no captured rank, at")
    A("           inverse-propensity weight one (IPS) or as pairwise")
    A("           evidence (preference).")
    A("  'drop'   removes that evidence entirely.")
    A("  'below-last' places the expert one rank below the deepest result")
    A("           captured for the query.")
    A("")


def report_orderings(configs, A):
    A("DISTINCT SYSTEM ORDERINGS OVER THE CONFIGURATION SPACE")
    A("=" * 78)
    groups = OrderedDict()
    for c in configs:
        groups.setdefault(tuple(c.ordering()), []).append(c.label)
    A("  configurations examined : {}".format(len(configs)))
    A("  distinct orderings      : {}".format(len(groups)))
    A("")
    for i, (order, labels) in enumerate(groups.items(), 1):
        A("  ordering {}: {}".format(i, " > ".join(order)))
        A("    {} configuration(s):".format(len(labels)))
        for lab in labels:
            A("      {}".format(lab))
        A("")
    if len(groups) > 1:
        A("  Pairwise tau between the distinct orderings:")
        for i, o1 in enumerate(groups, 1):
            for j, o2 in enumerate(groups, 1):
                if j <= i:
                    continue
                x = [o1.index(s) for s in SYSTEMS]
                y = [o2.index(s) for s in SYSTEMS]
                A("    ordering {} vs {} : tau = {:+.3f}".format(
                    i, j, kendall_tau_b(x, y)))
        A("")
    return groups


def report_tau_ladder(A):
    A("HOW BLUNT IS TAU WITH {} SYSTEMS?".format(len(SYSTEMS)))
    A("=" * 78)
    pairs = len(SYSTEMS) * (len(SYSTEMS) - 1) // 2
    A("  {} systems give {} system pairs, so tau can only take these values:"
      .format(len(SYSTEMS), pairs))
    A("")
    A("    {:<14}{:<10}".format("swapped pairs", "tau"))
    for k, t in tau_ladder(len(SYSTEMS)):
        A("    {:<14}{:+.3f}".format(k, t))
    A("")
    A("  One adjacent swap costs {:.1f}.  Tau therefore cannot express"
      .format(2.0 / pairs))
    A("  'almost the same order', which is why the per-system score")
    A("  correlation below is reported alongside it rather than instead")
    A("  of it.")
    A("")


def report_single_factor(configs, A):
    """The decision-tree question: change ONE choice, hold the rest."""
    A("SINGLE-FACTOR CONTRASTS")
    A("=" * 78)
    A("  Pairs of configurations identical in every category but one.")
    A("  This is the decision-tree question: having fixed everything else,")
    A("  does this one choice change the experimental outcome?")
    A("")
    buckets = OrderedDict((f, []) for f in FACTORS)
    for a, b in itertools.combinations(configs, 2):
        diff = differing_factors(a, b)
        if len(diff) != 1:
            continue
        f = diff[0]
        buckets[f].append((a, b, kendall_tau_b(a.scores, b.scores),
                           pearson(a.scores, b.scores),
                           spearman(a.scores, b.scores)))

    for f in FACTORS:
        rows = buckets[f]
        if not rows:
            continue
        A("  " + "-" * 74)
        A("  FACTOR: {}   ({} contrast(s))".format(f, len(rows)))
        A("  " + "-" * 74)
        A("    {:<{w}}{:<{w}}{:>7}{:>10}{:>10}{:>9}".format(
            "configuration A", "configuration B", "tau", "pearson",
            "spearman", "order", w=LW))
        for a, b, tau, r, rho in rows:
            A("    {:<{w}}{:<{w}}{:>+7.3f}{:>+10.4f}{:>+10.3f}{:>9}".format(
                a.label, b.label, tau, r, rho,
                "same" if tau == 1.0 else "DIFFERS", w=LW))
        n_same = sum(1 for _, _, t, _, _ in rows if t == 1.0)
        A("")
        A("    order preserved in {}/{} contrasts".format(n_same, len(rows)))
        worst = min(rows, key=lambda t: t[3])
        A("    lowest per-system Pearson: {:.4f}  ({} vs {})".format(
            worst[3], worst[0].label, worst[1].label))
        A("")
    return buckets


def report_matrix(configs, A):
    A("FULL PAIRWISE CONFIGURATION MATRIX")
    A("=" * 78)
    A("  Lower triangle: Kendall tau over system order.")
    A("  Upper triangle: Pearson r over the {} per-system means."
      .format(len(SYSTEMS)))
    A("  No p-values: {} points cannot support one.".format(len(SYSTEMS)))
    A("  Row numbers follow the legend above.")
    A("")
    A("  {:<6}".format("") + "".join(
        "{:>6}".format(i + 1) for i in range(len(configs))))
    for i, a in enumerate(configs):
        cells = []
        for j, b in enumerate(configs):
            if i == j:
                cells.append("{:>6}".format("."))
            elif j < i:
                cells.append("{:>6.2f}".format(
                    kendall_tau_b(a.scores, b.scores)))
            else:
                cells.append("{:>6.3f}".format(pearson(a.scores, b.scores)))
        A("  {:<6}".format(i + 1) + "".join(cells))
    A("")
    taus = [kendall_tau_b(a.scores, b.scores)
            for a, b in itertools.combinations(configs, 2)]
    rs = [pearson(a.scores, b.scores)
          for a, b in itertools.combinations(configs, 2)]
    A("  over all {} configuration pairs:".format(len(taus)))
    A("    tau     min {:+.3f}   median {:+.3f}   max {:+.3f}".format(
        min(taus), sorted(taus)[len(taus) // 2], max(taus)))
    A("    pearson min {:+.4f}   median {:+.4f}   max {:+.4f}".format(
        min(rs), sorted(rs)[len(rs) // 2], max(rs)))
    A("    pairs with identical order : {}/{} ({:.1%})".format(
        sum(1 for t in taus if t == 1.0), len(taus),
        sum(1 for t in taus if t == 1.0) / float(len(taus))))
    A("")


def report_swaps(configs, per_query, A):
    A("WHICH SYSTEM PAIRS EVER SWAP?")
    A("=" * 78)
    A("  For each pair of systems, the configurations in which the pair is")
    A("  ordered against the majority verdict.  Where per-query scores are")
    A("  available the mean paired difference and its 95% interval are")
    A("  given for the closest configuration, because a swap between two")
    A("  systems the collection cannot separate is not the same finding as")
    A("  a swap between two it can.")
    A("")
    for s1, s2 in itertools.combinations(range(len(SYSTEMS)), 2):
        wins1 = [c for c in configs if c.scores[s1] > c.scores[s2]]
        wins2 = [c for c in configs if c.scores[s2] > c.scores[s1]]
        if not wins1 or not wins2:
            A("  {:<11} vs {:<11} never swaps ({} always ahead)".format(
                SYSTEMS[s1], SYSTEMS[s2],
                SYSTEMS[s1] if wins1 else SYSTEMS[s2]))
            continue
        minority = wins1 if len(wins1) < len(wins2) else wins2
        ahead = SYSTEMS[s1] if minority is wins1 else SYSTEMS[s2]
        A("  {:<11} vs {:<11} SWAPS: {} ahead in {}/{}".format(
            SYSTEMS[s1], SYSTEMS[s2], ahead, len(minority), len(configs)))
        for c in minority:
            A("      {}".format(c.label))
        closest = min(configs,
                      key=lambda c: abs(c.scores[s1] - c.scores[s2]))
        gaps = [abs(c.scores[s1] - c.scores[s2]) for c in configs]
        A("      |gap| min {:.4f} ({})   max {:.4f}".format(
            min(gaps), closest.label, max(gaps)))
        a = per_query.get((closest.label, SYSTEMS[s1]))
        b = per_query.get((closest.label, SYSTEMS[s2]))
        if a and b and len(a) == len(b):
            diffs = [x - y for x, y in zip(a, b)]
            m, hw, n = mean_ci(diffs)
            if not math.isnan(hw):
                A("      paired difference there: {:+.4f} "
                  "(95% CI {:+.4f} to {:+.4f}, n={})".format(
                      m, m - hw, m + hw, n))
    A("")


# ── figures ─────────────────────────────────────────────────────────────────

def _score_figure(configs, per_query, out_dir, metric_name, narrow=False):
    """Large, publication-readable configuration figure."""
    import matplotlib.pyplot as plt
    import matplotlib.transforms as transforms

    bm25 = SYSTEMS.index("BM25")
    order = sorted(configs, key=lambda c: -c.scores[bm25])
    xs = list(range(len(order)))

    # ---------------------------------------------------------
    # 95% confidence intervals
    # ---------------------------------------------------------
    halfwidths = {}

    for c in order:
        for system in SYSTEMS:
            vals = per_query.get((c.label, system))
            if vals:
                halfwidths[(c.label, system)] = mean_ci(vals)[1]


    # CHECK 1: Print the confidence interval for every point
    print("\n===== FIGURE 5: CONFIDENCE INTERVAL CHECK =====")

    for c in order:
        print("\n", c.label)

        for system in SYSTEMS:
            vals = per_query[(c.label, system)]

            mean, halfwidth, n = mean_ci(vals)

            print(
                "  {:<12} n={:<4} mean={:.4f} CI half-width={:.4f}".format(
                    system,
                    n,
                    mean,
                    halfwidth
                )
            )            
    # CHECK 2: Independently verify one point: Binary / BM25

    vals = per_query[("Binary", "BM25")]

    n = len(vals)
    mean = sum(vals) / n

    variance = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(variance)

    se = sd / math.sqrt(n)
    ci_half = 1.96 * se

    print("\n===== MANUAL CHECK: BINARY / BM25 =====")
    print("Number of queries =", n)
    print("Mean              =", mean)
    print("Standard deviation=", sd)
    print("Standard error    =", se)
    print("CI half-width     =", ci_half)
    print("95% CI lower      =", mean - ci_half)
    print("95% CI upper      =", mean + ci_half)    

    # CHECK 3: Independently verify a very different point
    # IPS deepest+1 C2 / SPECTER2

    vals = per_query[("IPS: deepest+1 (C2)", "SPECTER2")]

    n = len(vals)
    mean = sum(vals) / n

    variance = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(variance)

    se = sd / math.sqrt(n)
    ci_half = 1.96 * se

    print("\n===== MANUAL CHECK: IPS DEEPEST+1 C2 / SPECTER2 =====")
    print("Number of queries =", n)
    print("Mean              =", mean)
    print("Standard deviation=", sd)
    print("Standard error    =", se)
    print("CI half-width     =", ci_half)
    print("95% CI lower      =", mean - ci_half)
    print("95% CI upper      =", mean + ci_half)  
    # CHECK 4: Compare the underlying distributions

    print("\n===== UNDERLYING DISTRIBUTION CHECK =====")

    for label, system in [
        ("Binary", "BM25"),
        ("IPS: deepest+1 (C2)", "SPECTER2")
    ]:
        vals = per_query[(label, system)]

        n = len(vals)
        zeros = sum(v == 0 for v in vals)
        nonzeros = n - zeros

        print("\n", label, "/", system)
        print("Total queries     =", n)
        print("Zero scores       =", zeros)
        print("Non-zero scores   =", nonzeros)
        print("Percent zero      =", 100 * zeros / n)
        print("Minimum           =", min(vals))
        print("Maximum           =", max(vals))  
        # CHECK 5: Look at the shape of the two distributions

    print("\n===== DISTRIBUTION SHAPE CHECK =====")

    for label, system in [
        ("Binary", "BM25"),
        ("IPS: deepest+1 (C2)", "SPECTER2")
    ]:
        vals = sorted(per_query[(label, system)])

        n = len(vals)

        def percentile(p):
            index = int((n - 1) * p)
            return vals[index]

        print("\n", label, "/", system)
        print("Mean       =", sum(vals) / n)
        print("Median     =", percentile(0.50))
        print("25th pct   =", percentile(0.25))
        print("75th pct   =", percentile(0.75))
        print("90th pct   =", percentile(0.90))
        print("Scores = 0 =", sum(v == 0 for v in vals))
        print("Scores > .5=", sum(v > 0.5 for v in vals))
        print("Scores > .8=", sum(v > 0.8 for v in vals))

        # CHECK 6: Relationship between mean and CI half-width
    print("\n===== MEAN vs CI RELATIONSHIP =====")

    all_means = []
    all_cis = []

    for c in order:
        for system in SYSTEMS:
            vals = per_query[(c.label, system)]

            mean, halfwidth, n = mean_ci(vals)

            all_means.append(mean)
            all_cis.append(halfwidth)

    r = pearson(all_means, all_cis)

    print("Number of points =", len(all_means))
    print("Pearson correlation between mean and CI half-width =", r)
    print("Smallest CI half-width =", min(all_cis))
    print("Largest CI half-width  =", max(all_cis))

    # =========================================================
    # LARGE PUBLICATION FIGURE
    # =========================================================
    fig, ax = plt.subplots(figsize=(16, 7.2))

    markers = ["o", "s", "^", "D", "v"]
    offsets = [-0.28, -0.14, 0.0, 0.14, 0.28]

    # ---------------------------------------------------------
    # Scores and confidence intervals
    # ---------------------------------------------------------
    for si, system in enumerate(SYSTEMS):

        xv = [x + offsets[si] for x in xs]
        ys = [c.scores[si] for c in order]

        es = [
            halfwidths.get(
                (c.label, system),
                float("nan")
            )
            for c in order
        ]

        yerr = (
            es
            if any(not math.isnan(e) for e in es)
            else None
        )

        ax.errorbar(
            xv,
            ys,
            yerr=yerr,
            fmt=markers[si],

            # BIGGER POINTS
            markersize=9,

            linestyle="none",

            # THICKER ERROR BARS
            elinewidth=1.8,
            capsize=4,
            capthick=1.6,

            label=system,
            zorder=3,
        )

    # =========================================================
    # X AXIS
    # =========================================================

    ax.set_xticks(xs)
    ax.set_xticklabels([])

    ax.tick_params(
        axis="x",
        length=7,
        width=1.3
    )

    trans = transforms.blended_transform_factory(
        ax.transData,
        ax.transAxes
    )

    # ---------------------------------------------------------
    # BIG staggered labels
    # ---------------------------------------------------------
    for i, c in enumerate(order):

        if i % 2 == 0:
            y_text = -0.035
        else:
            y_text = -0.125

        ax.text(
            i,
            y_text,
            c.axis_label(),
            transform=trans,
            ha="center",
            va="top",

            # BIG CONFIGURATION LABELS
            fontsize=14,

            clip_on=False,
        )

        # guide line for lower labels
        if i % 2 == 1:
            ax.plot(
                [i, i],
                [-0.045, -0.105],
                transform=trans,
                color="0.65",
                linewidth=1.0,
                clip_on=False,
            )

    ax.set_xlim(-0.65, len(order) - 0.35)

    # =========================================================
    # Y AXIS
    # =========================================================

    ax.set_ylabel(
        "Mean {}".format(metric_name),

        # BIG Y-AXIS TITLE
        fontsize=20,

        labelpad=15
    )

    # BIG Y TICK NUMBERS
    ax.tick_params(
        axis="y",
        labelsize=16,
        length=7,
        width=1.3
    )

    # =========================================================
    # X AXIS EXPLANATION
    # =========================================================

    ax.set_xlabel(
        "Click-to-qrel configuration (ordered by BM25 mean NDCG@10)",

        # BIG AXIS EXPLANATION
        fontsize=18,

        labelpad=75
    )

    # =========================================================
    # GRID
    # =========================================================

    ax.grid(
        axis="y",
        alpha=0.25,
        linewidth=1.0
    )

    # =========================================================
    # LEGEND
    # =========================================================

    ax.legend(
        # BIG LEGEND
        fontsize=16,

        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        frameon=False,

        markerscale=1.3,
        handletextpad=0.6,
        columnspacing=1.8,
    )

    # =========================================================
    # SPACE FOR LARGE LABELS
    # =========================================================

    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        top=0.82,
        bottom=0.34,
    )

    # =========================================================
    # SAVE
    # =========================================================

    p = os.path.join(
        out_dir,
        "system_score_by_configuration.pdf"
    )

    fig.savefig(
        p,
        bbox_inches="tight"
    )

    fig.savefig(
        p.replace(".pdf", ".png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return p



def plot_pair_difference(configs, per_query, out_dir,
                         sys_a="SBERT", sys_b="SPECTER2",
                         metric_name=METRIC_NAME):
    """Paired difference between the only two systems that exchange places.

    For each configuration, compute the per-query difference sys_a - sys_b
    on the same queries, then plot the mean paired difference with its 95% CI.
    """
    import matplotlib.pyplot as plt

    ia = SYSTEMS.index(sys_a)
    ib = SYSTEMS.index(sys_b)
    order = sorted(configs, key=lambda c: c.scores[ia] - c.scores[ib])
    ys = list(range(len(order)))

    means = []
    errs = []
    intervals_include_zero = []

    for c in order:
        a = per_query[(c.label, sys_a)]
        b = per_query[(c.label, sys_b)]
        if len(a) != len(b):
            raise RuntimeError(
                "Paired comparison requires equal query counts for {}: {} vs {}"
                .format(c.label, len(a), len(b))
            )
        diffs = [x - y for x, y in zip(a, b)]
        m, hw, n = mean_ci(diffs)
        means.append(m)
        errs.append(hw)
        intervals_include_zero.append((m - hw) <= 0 <= (m + hw))

        print(
            "PAIR CI {:<42} mean={:+.4f}  95% CI [{:+.4f}, {:+.4f}]  n={}"
            .format(c.label, m, m - hw, m + hw, n)
        )

    fig, ax = plt.subplots(figsize=(4.8, 4.3))

    colors = [
        "#c0392b" if c.mechanism == "IPS" else "#1f4e79"
        for c in order
    ]

    for y, m, e, col in zip(ys, means, errs, colors):
        ax.errorbar(
            m, y, xerr=e, fmt="o", ms=3.4,
            color=col, ecolor=col, elinewidth=0.9, capsize=2, zorder=3
        )

    ax.axvline(0, color="black", lw=0.8, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([c.axis_label() for c in order], fontsize=6.5)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel(
        "Mean paired difference, {} - {} ({})".format(
            sys_a, sys_b, metric_name
        ),
        fontsize=8
    )
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    ax.grid(axis="y", visible=False)

    # Small legend explaining the colour encoding.
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", linestyle="none",
               markerfacecolor="#c0392b", markeredgecolor="#c0392b",
               markersize=4, label="IPS"),
        Line2D([0], [0], marker="o", linestyle="none",
               markerfacecolor="#1f4e79", markeredgecolor="#1f4e79",
               markersize=4, label="Other"),
    ]
    ax.legend(handles=handles, fontsize=6.5, frameon=False, loc="lower right")

    fig.tight_layout(pad=0.3)
    p = os.path.join(out_dir, "pair_difference.pdf")
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(p.replace(".pdf", ".png"), dpi=300,
                bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    print(
        "Paired CIs including zero: {}/{}".format(
            sum(intervals_include_zero), len(intervals_include_zero)
        )
    )
    return p

def make_figures(configs, out_dir, per_query=None,
                 metric_name=METRIC_NAME, narrow=False):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:                      # pragma: no cover
        print("matplotlib unavailable ({}); figures skipped".format(exc))
        return []

    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    by_label = {c.label: c for c in configs}
    written = []

    # 1. the headline single-factor contrasts, one panel each
    picks = [
        ("Preference: time (C1)", "Preference: time+lex (C1)", "session rule"),
        ("Preference: time (C1)", "Preference: time, exclude unranked (C1)", "unranked (pref)"),
        ("IPS: weight-1 (C1)", "IPS: deepest+1 (C1)", "unranked (IPS)"),
        ("IPS: weight-1 (C1)", "IPS: exclude unranked (C1)", "unranked (IPS)"),
        ("Preference: time (C1)", "Preference: time (C3)", "capture (pref)"),
        ("IPS: weight-1 (C1)", "IPS: weight-1 (C3)", "capture (IPS)"),
        ("Binary", "Preference: time (C1)", "mechanism"),
        ("Binary", "Log-continuous", "mechanism"),
    ]
    picks = [p for p in picks if p[0] in by_label and p[1] in by_label]
    if picks:
        ncol = 4
        nrow = int(math.ceil(len(picks) / float(ncol)))
        fig, axes = plt.subplots(nrow, ncol,
                                 figsize=(3.05 * ncol, 3.05 * nrow))
        axes = [axes] if len(picks) == 1 else list(axes.ravel())
        for ax, (la, lb, factor) in zip(axes, picks):
            a, b = by_label[la], by_label[lb]
            ax.scatter(a.scores, b.scores, s=34, zorder=3,
                       color="#1f4e79", edgecolor="white", linewidth=0.6)
            lo = min(a.scores + b.scores)
            hi = max(a.scores + b.scores)
            pad = 0.08 * (hi - lo) if hi > lo else 0.01
            n = len(a.scores)
            mx, my = sum(a.scores) / n, sum(b.scores) / n
            sxx = sum((v - mx) ** 2 for v in a.scores)
            sxy = sum((v - mx) * (w - my) for v, w in zip(a.scores, b.scores))
            if sxx:
                slope = sxy / sxx
                icpt = my - slope * mx
                xr = [lo - pad, hi + pad]
                ax.plot(xr, [slope * x + icpt for x in xr],
                        color="#c0392b", linewidth=1.0, zorder=2)
            for i, system in enumerate(SYSTEMS):
                ax.annotate(system, (a.scores[i], b.scores[i]),
                            textcoords="offset points", xytext=(4, 3),
                            fontsize=6.0, color="#333333")
            ax.set_xlabel(la, fontsize=7.0)
            ax.set_ylabel(lb, fontsize=7.0)
            ax.set_title("{}\nr = {:.4f}   tau = {:+.2f}".format(
                factor, pearson(a.scores, b.scores),
                kendall_tau_b(a.scores, b.scores)), fontsize=8)
            ax.tick_params(labelsize=6.5)
            ax.grid(alpha=0.25, linewidth=0.5)
        for ax in axes[len(picks):]:
            ax.axis("off")
        fig.tight_layout()
        p = os.path.join(out_dir, "configuration_scatter.pdf")
        fig.savefig(p, bbox_inches="tight")
        fig.savefig(p.replace(".pdf", ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)
        written.append(p)

    # 2. the replacement for the old rank-versus-configuration plot
    if per_query:
        written.append(_score_figure(configs, per_query, out_dir,
                                     metric_name, narrow=False))
        if narrow:
            written.append(_score_figure(configs, per_query, out_dir,
                                         metric_name, narrow=True))

        # Paired SBERT-SPECTER2 difference across all 20 configurations.
        written.append(plot_pair_difference(configs, per_query, out_dir,
                                            sys_a="SBERT",
                                            sys_b="SPECTER2",
                                            metric_name=metric_name))
    return written


def write_latex_tables(configs, buckets, out_dir):
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    paths = []

    p = os.path.join(out_dir, "table_configurations.tex")
    with open(p, "w", encoding="utf-8") as f:
        f.write("% generated by configuration_comparison.py\n")
        f.write("\\begin{tabular}{llllr}\n\\toprule\n")
        f.write("Configuration & Mechanism & Unranked clicks & Capture & "
                "Queries \\\\\n\\midrule\n")
        for c in configs:
            f.write("{} & {} & {} & {} & {} \\\\\n".format(
                c.label, c.mechanism,
                c.unranked if c.unranked != "-" else "n/a",
                CAPTURE_NAMES[c.capture] if c.capture != "-" else "n/a",
                c.n_queries if c.n_queries else ""))
        f.write("\\bottomrule\n\\end{tabular}\n")
    paths.append(p)

    p = os.path.join(out_dir, "table_single_factor.tex")
    with open(p, "w", encoding="utf-8") as f:
        f.write("% generated by configuration_comparison.py\n")
        f.write("\\begin{tabular}{llcccc}\n\\toprule\n")
        f.write("Factor & Contrast & {$\\tau$} & {Pearson $r$} & "
                "{Spearman $\\rho$} & Order \\\\\n\\midrule\n")
        for fac in FACTORS:
            rows = buckets.get(fac, [])
            if not rows:
                continue
            for i, (a, b, tau, r, rho) in enumerate(rows):
                f.write("{} & {} vs.\\ {} & {:.2f} & {:.4f} & {:.3f} & {} "
                        "\\\\\n".format(
                            fac if i == 0 else "", a.label, b.label,
                            tau, r, rho,
                            "same" if tau == 1.0 else "differs"))
            f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    paths.append(p)

    p = os.path.join(out_dir, "table_tau_ladder.tex")
    with open(p, "w", encoding="utf-8") as f:
        f.write("% generated by configuration_comparison.py\n")
        f.write("\\begin{tabular}{cc}\n\\toprule\n")
        f.write("Swapped system pairs & $\\tau$ \\\\\n\\midrule\n")
        for k, t in tau_ladder(len(SYSTEMS)):
            f.write("{} & {:.1f} \\\\\n".format(k, t))
        f.write("\\bottomrule\n\\end{tabular}\n")
    paths.append(p)
    return paths


def main():
    args = sys.argv[1:]
    directory = PER_QUERY_DIR
    narrow = False
    if "--narrow" in args:
        narrow = True
        args.remove("--narrow")
    if "--dir" in args:
        i = args.index("--dir")
        if i + 1 >= len(args):
            sys.exit("--dir needs a path")
        directory = args[i + 1]
        args = args[:i] + args[i + 2:]
    if args:
        directory = args[0]

    if not os.path.isdir(directory):
        sys.exit("Not a directory: {}\nSet PER_QUERY_DIR or pass --dir."
                 .format(directory))

    configs, per_query = load_per_query_directory(directory)

    d = []
    A = d.append
    A("CONFIGURATION COMPARISON")
    A("=" * 78)
    A("  metric         : {}".format(METRIC_NAME))
    A("  systems        : {}".format(", ".join(SYSTEMS)))
    A("  source         : {}".format(directory))
    A("  configurations : {}".format(len(configs)))
    A("")
    A("  A configuration is one choice from every category:")
    A("    mechanism / capture / unranked-click policy / session rule.")
    A("  The outcome compared is the ORDER the configuration imposes on")
    A("  the systems, not the absolute scores, which are not on a common")
    A("  scale when the configurations judge different pairs.")
    A("")

    report_legend(configs, A)
    check_against_published(configs, A)
    report_orderings(configs, A)
    report_tau_ladder(A)
    buckets = report_single_factor(configs, A)
    report_swaps(configs, per_query, A)
    report_matrix(configs, A)

    text = "\n".join(d) + "\n"
    print(text)

    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    with open(os.path.join(OUT_DIR, "configuration_comparison.txt"), "w",
              encoding="utf-8") as f:
        f.write(text)

    figs = make_figures(configs, OUT_DIR, per_query, METRIC_NAME, narrow)
    tex = write_latex_tables(configs, buckets, OUT_DIR)
    for p in figs + tex + [os.path.join(OUT_DIR,
                                        "configuration_comparison.txt")]:
        print("wrote {}".format(p))


if __name__ == "__main__":
    main()