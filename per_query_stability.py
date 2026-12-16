from __future__ import annotations

import csv
import itertools
import math
import os
from pathlib import Path
from statistics import NormalDist

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


# ---------------------------------------------------------------------------
# Paths / metric
# ---------------------------------------------------------------------------

PER_QUERY_DIR = Path(
    "data/"
    "EF_System/eval_out/per_query"
)
OUT_DIR = Path(
    "data/"
    "EF_System/figs"
)

METRIC_NAME = "NDCG@10"
SCORE_FIELD = "ndcg@10"

SYSTEMS = ["BM25", "ColBERTv2", "BGE-M3", "SBERT", "SPECTER2"]

FILE_PREFIX = {
    "BM25": "bm25_best",
    "ColBERTv2": "colbert_best",
    "BGE-M3": "bgem3_best",
    "SBERT": "sbert_best",
    "SPECTER2": "specter_best",
}

# LNCS text width is 122 mm.  Figures are drawn at printed size.
LNCS_WIDTH_IN = 4.80

# Marginal density strips: "strips" or "none".
DENSITY_MODE = "none"
STRIP_BINS = 44


# ---------------------------------------------------------------------------
# The same 20 configurations as the main configuration-comparison script.
# label, candidate file suffixes
# ---------------------------------------------------------------------------

SPECS = [
    ("Binary", ["binary"]),
    ("Log-continuous", ["log_continuous"]),

    ("IPS: weight-1 (C1)", ["IPS_w1_c1"]),
    ("IPS: weight-1 (C2)", ["IPS_w1_c2", "IPS_w2_c2"]),
    ("IPS: weight-1 (C3)", ["IPS_w1_c3", "IPS_w3_c3"]),

    ("IPS: deepest+1 (C1)", ["IPS_deepest_plus_one_c1"]),
    ("IPS: deepest+1 (C2)", ["IPS_deepest_plus_one_c2"]),
    ("IPS: deepest+1 (C3)", ["IPS_deepest_plus_one_c3"]),

    ("IPS: exclude unranked (C1)", ["IPS_drop_c1"]),
    ("IPS: exclude unranked (C2)", ["IPS_drop_c2"]),
    ("IPS: exclude unranked (C3)", ["IPS_drop_c3"]),

    ("Preference: time (C1)", ["Preference_c1"]),
    ("Preference: time (C2)", ["Preference_c2"]),
    ("Preference: time (C3)", ["Preference_c3"]),

    ("Preference: time+lex (C1)", ["Preference_timelex_c1"]),
    ("Preference: time+lex (C2)", ["Preference_timelex_c2"]),
    ("Preference: time+lex (C3)", ["Preference_timelex_c3"]),

    ("Preference: time, exclude unranked (C1)", ["Preference_norank_c1"]),
    ("Preference: time, exclude unranked (C2)", ["Preference_norank_c2"]),
    ("Preference: time, exclude unranked (C3)", ["Preference_norank_c3"]),
]

if len(SPECS) != 20:
    raise RuntimeError("Expected 20 configurations.")


# ---------------------------------------------------------------------------
# Figure 1 contrasts
#
# MAIN_PAIRS is the four-panel figure for the paper: one contrast per
# factor, plus the second missing-rank contrast, which is the weakest
# agreement in the whole space.  The session-rule contrast (r = 0.998) is
# stated in the text instead, because a near-perfect panel is not worth a
# quarter of a figure.
#
# SUPP_PAIRS is the eight-panel version, written as a supplementary file.
# ---------------------------------------------------------------------------

MAIN_PAIRS = [
    ("Binary", "Log-continuous", "mechanism"),

    ("Preference: time (C1)",
     "Preference: time (C3)",
     "capture: Preference"),

    ("IPS: weight-1 (C1)",
     "IPS: deepest+1 (C1)",
     "unranked: IPS"),

    ("IPS: deepest+1 (C1)",
     "IPS: exclude unranked (C1)",
     "unranked: IPS"),
]

SUPP_PAIRS = [
    ("Binary", "Log-continuous", "mechanism"),

    ("Preference: time (C1)",
     "Preference: time (C3)",
     "capture: Preference"),

    ("IPS: weight-1 (C1)",
     "IPS: weight-1 (C3)",
     "capture: IPS"),

    ("Preference: time (C1)",
     "Preference: time+lex (C1)",
     "session rule"),

    ("Preference: time (C1)",
     "Preference: time, exclude unranked (C1)",
     "unranked: Preference"),

    ("IPS: weight-1 (C1)",
     "IPS: deepest+1 (C1)",
     "unranked: IPS"),

    ("IPS: weight-1 (C1)",
     "IPS: exclude unranked (C1)",
     "unranked: IPS"),

    ("IPS: deepest+1 (C1)",
     "IPS: exclude unranked (C1)",
     "unranked: IPS"),
]


# Figure 2 defaults.
PAIR_CONFIG = "Preference: time (C1)"
PAIR_SYSTEM_A = "ColBERTv2"
PAIR_SYSTEM_B = "SPECTER2"
BASE_SYSTEM = "BM25"

ZERO = 1e-12


# ---------------------------------------------------------------------------
# File loading -- IMPORTANT: keep qid, do not align vectors by row number.
# ---------------------------------------------------------------------------

def resolve_file(directory, prefix, suffixes):
    """Resolve prefix__suffix.tsv case-insensitively."""
    directory = Path(directory)
    index = {p.name.lower(): p for p in directory.iterdir() if p.is_file()}

    tried = []
    for suffix in suffixes:
        name = "{}__{}.tsv".format(prefix, suffix)
        tried.append(name)
        hit = index.get(name.lower())
        if hit is not None:
            return hit

    raise FileNotFoundError(
        "Could not find a per-query file. Tried:\n  " + "\n  ".join(tried)
    )


def read_per_query_tsv(path, field=SCORE_FIELD):
    """Return {qid: score}. Duplicate qids are rejected."""
    scores = {}

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")

        if reader.fieldnames is None:
            raise ValueError("No header in {}".format(path))
        if "qid" not in reader.fieldnames:
            raise ValueError("No qid column in {}".format(path))
        if field not in reader.fieldnames:
            raise ValueError(
                "{} not found in {}. Available fields: {}".format(
                    field, path, reader.fieldnames
                )
            )

        for row in reader:
            qid = str(row["qid"]).strip()
            if not qid:
                continue
            if qid in scores:
                raise ValueError("Duplicate qid {} in {}".format(qid, path))
            try:
                scores[qid] = float(row[field])
            except (TypeError, ValueError):
                raise ValueError(
                    "Bad {} value for qid {} in {}".format(field, qid, path)
                )

    return scores


def load_all_per_query(directory):
    """Return {(configuration_label, system): {qid: score}}."""
    data = {}
    files = {}

    for label, suffixes in SPECS:
        for system in SYSTEMS:
            path = resolve_file(directory, FILE_PREFIX[system], suffixes)
            data[(label, system)] = read_per_query_tsv(path)
            files[(label, system)] = path

    return data, files


def align_two(a, b):
    """Align two score dictionaries on the SAME qids."""
    common = sorted(set(a) & set(b))
    return common, [a[q] for q in common], [b[q] for q in common]


def align_three(a, b, c):
    """Align three score dictionaries on the SAME qids."""
    common = sorted(set(a) & set(b) & set(c))
    return (
        common,
        [a[q] for q in common],
        [b[q] for q in common],
        [c[q] for q in common],
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def ranks(values):
    """Average ranks for ties, ascending; suitable for Spearman."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mid = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = mid
        i = j + 1
    return out


def pearson(x, y):
    if len(x) < 2 or len(x) != len(y):
        return float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    sxx = sum((v - mx) ** 2 for v in x)
    syy = sum((v - my) ** 2 for v in y)
    if sxx == 0 or syy == 0:
        return float("nan")
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sxx * syy)


def spearman(x, y):
    if len(x) < 2:
        return float("nan")
    return pearson(ranks(x), ranks(y))


def lsq(x, y):
    """y = slope*x + intercept."""
    if len(x) < 2:
        return float("nan"), float("nan")
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if sxx == 0:
        return float("nan"), float("nan")
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    slope = sxy / sxx
    intercept = my - slope * mx
    return slope, intercept


def mean_ci(values, conf=0.95):
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = sum(values) / n
    if n < 2:
        return m, float("nan"), n
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    z = NormalDist().inv_cdf(0.5 + conf / 2.0)
    return m, z * math.sqrt(var / n), n


def construction_stats(x, y):
    """Statistics answering 'are the same queries staying together?'.

    The fit and the residuals use the queries that are non-zero under at
    least one construction, matching the displayed cloud and the displayed
    correlation.  All-query values are kept for the CSV.
    """
    n = len(x)
    nonzero_pairs = [(a, b) for a, b in zip(x, y)
                     if abs(a) > ZERO or abs(b) > ZERO]

    if len(nonzero_pairs) >= 2:
        xn = [a for a, _ in nonzero_pairs]
        yn = [b for _, b in nonzero_pairs]
        r_nz = pearson(xn, yn)
        rho_nz = spearman(xn, yn)
        slope, intercept = lsq(xn, yn)
    else:
        xn = yn = []
        r_nz = rho_nz = float("nan")
        slope, intercept = float("nan"), float("nan")

    # Residual in y-space around the fitted line, over the plotted queries.
    if not math.isnan(slope) and xn:
        abs_res = [abs(b - (slope * a + intercept)) for a, b in zip(xn, yn)]
        mean_abs_res = sum(abs_res) / len(abs_res)
        s = sorted(abs_res)
        mid = len(s) // 2
        med_abs_res = (
            s[mid] if len(s) % 2
            else (s[mid - 1] + s[mid]) / 2.0
        )
    else:
        mean_abs_res = med_abs_res = float("nan")

    return {
        "n": n,
        "both_zero": sum(
            1 for a, b in zip(x, y)
            if abs(a) <= ZERO and abs(b) <= ZERO
        ),
        "n_nonzero": len(nonzero_pairs),
        "x_nonzero": xn,
        "y_nonzero": yn,
        "r_all": pearson(x, y),
        "rho_all": spearman(x, y),
        "r_nonzero": r_nz,
        "rho_nonzero": rho_nz,
        "slope": slope,
        "intercept": intercept,
        "mean_abs_residual_y": mean_abs_res,
        "median_abs_residual_y": med_abs_res,
    }


def short_label(label):
    replacements = [
        ("Preference: time, exclude unranked", "Pref: exclude"),
        ("Preference: time+lex", "Pref: time+lex"),
        ("Preference: time", "Pref: time"),
        ("IPS: exclude unranked", "IPS: exclude"),
        ("IPS: weight-1", "IPS: weight-1"),
        ("IPS: deepest+1", "IPS: deepest+1"),
        ("Log-continuous", "Log-cont."),
    ]
    out = label
    for old, new in replacements:
        out = out.replace(old, new)
    return out


# ---------------------------------------------------------------------------
# Marginal density strips
# ---------------------------------------------------------------------------

def add_density_strips(ax, x, y, lo, hi, fontsize):
    """Grayscale one-dimensional histograms along the bottom and left edges.

    Dark means many queries at that score, white means none.  Overlapping
    dots hide the size of the cluster near the origin; these strips show it.
    Counts are drawn on a logarithmic scale, because the pile at zero is an
    order of magnitude larger than anything else.
    """
    if not x:
        return

    cx, _ = np.histogram(x, bins=STRIP_BINS, range=(lo, hi))
    cy, _ = np.histogram(y, bins=STRIP_BINS, range=(lo, hi))
    vmax = max(cx.max(), cy.max(), 1)
    norm = LogNorm(vmin=0.7, vmax=vmax)

    # Top and right edges, not bottom and left: the tick labels live on
    # the bottom and left, and a strip placed there covers them.
    axt = ax.inset_axes([0.0, 1.015, 1.0, 0.05])
    axt.imshow(np.ma.masked_equal(cx, 0)[None, :], aspect="auto",
               cmap="Greys", norm=norm, extent=(lo, hi, 0, 1),
               interpolation="nearest")
    axr = ax.inset_axes([1.015, 0.0, 0.05, 1.0])
    axr.imshow(np.ma.masked_equal(cy, 0)[::-1, None], aspect="auto",
               cmap="Greys", norm=norm, extent=(0, 1, lo, hi),
               interpolation="nearest")

    for a in (axt, axr):
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for spine in a.spines.values():
            spine.set_linewidth(0.4)


# ---------------------------------------------------------------------------
# FIGURE 1 -- BM25 query-level construction stability
# ---------------------------------------------------------------------------

def figure_bm25_construction_stability(data, out_dir, pairs, ncols,
                                       stem, figsize, fontsize=6.4,
                                       density=True):
    """BM25 per-query stability across selected qrels-construction contrasts.

    Each point is the same qid under two constructions.  Queries that score
    zero under BOTH constructions are excluded from the cloud, because they
    carry no information about agreement and would otherwise pile up
    invisibly at the origin; their count is printed in the panel.  The
    displayed r is computed over exactly the queries that are plotted.
    """
    nrows = int(math.ceil(len(pairs) / float(ncols)))

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    rows = []

    for ax, (label_a, label_b, contrast) in zip(axes, pairs):
        qids, x, y = align_two(data[(label_a, "BM25")],
                               data[(label_b, "BM25")])
        st = construction_stats(x, y)
        xn, yn = st["x_nonzero"], st["y_nonzero"]

        rows.append({
            "contrast": contrast,
            "construction_a": label_a,
            "construction_b": label_b,
            "n_common": st["n"],
            "n_plotted": st["n_nonzero"],
            "both_zero": st["both_zero"],
            "pearson_all": st["r_all"],
            "pearson_nonzero": st["r_nonzero"],
            "spearman_all": st["rho_all"],
            "spearman_nonzero": st["rho_nonzero"],
            "slope": st["slope"],
            "intercept": st["intercept"],
            "median_abs_residual_y": st["median_abs_residual_y"],
        })

        ax.scatter(xn, yn, s=5, alpha=0.30, linewidths=0, zorder=3,
                   color="#1f4e79")

        lo, hi = 0.0, 1.0
        slope, intercept = st["slope"], st["intercept"]
        if not math.isnan(slope) and xn:
            xx = [min(xn), max(xn)]
            ax.plot(xx, [slope * v + intercept for v in xx],
                    lw=1.0, color="#c0392b", zorder=4)

        # Identity reference only when the two scales are comparable.
        xmax = max(xn) if xn else 0.0
        ymax = max(yn) if yn else 0.0
        if xmax > 0 and ymax > 0 and 0.75 <= (ymax / xmax) <= 1.25:
            ax.plot([lo, hi], [lo, hi], ls="--", lw=0.6, color="#888888",
                    zorder=2)

        ax.set_xlim(lo - 0.03, hi + 0.03)
        ax.set_ylim(lo - 0.03, hi + 0.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel(short_label(label_a), fontsize=fontsize)
        ax.set_ylabel(short_label(label_b), fontsize=fontsize)
        ax.set_title(r"$r = {:.3f}$".format(st["r_nonzero"]),
                     fontsize=fontsize + 0.8, pad=3)

        # How many queries were removed from the cloud, and therefore from r.
        ax.text(0.97, 0.05,
                "{} zero\nunder both".format(st["both_zero"]),
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=fontsize - 1.2, color="#555555")

        ax.tick_params(labelsize=fontsize - 0.6)
        ax.grid(alpha=0.20, linewidth=0.4)

        if density and DENSITY_MODE == "strips":
            add_density_strips(ax, xn, yn, lo, hi, fontsize)

    for ax in axes[len(pairs):]:
        ax.axis("off")

    fig.tight_layout(pad=0.4, h_pad=1.0, w_pad=1.2)

    pdf = Path(out_dir) / "{}.pdf".format(stem)
    png = pdf.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    csv_path = Path(out_dir) / "per_query_construction_stats.csv"
    write_dict_rows(csv_path, [{k: v for k, v in r.items()} for r in rows])

    return pdf, rows


# ---------------------------------------------------------------------------
# ALL 190 construction pairs for BM25 -- stats only, not 190 plot panels.
# ---------------------------------------------------------------------------

def all_pairwise_bm25_stats(data, out_dir):
    labels = [label for label, _ in SPECS]
    rows = []

    for label_a, label_b in itertools.combinations(labels, 2):
        qids, x, y = align_two(
            data[(label_a, "BM25")],
            data[(label_b, "BM25")],
        )
        st = construction_stats(x, y)

        rows.append({
            "construction_a": label_a,
            "construction_b": label_b,
            "n_common": st["n"],
            "n_nonzero": st["n_nonzero"],
            "both_zero": st["both_zero"],
            "pearson_all": st["r_all"],
            "pearson_nonzero": st["r_nonzero"],
            "spearman_all": st["rho_all"],
            "spearman_nonzero": st["rho_nonzero"],
            "slope": st["slope"],
            "intercept": st["intercept"],
            "median_abs_residual_y": st["median_abs_residual_y"],
        })

    path = Path(out_dir) / "per_query_all_pairs_stats.csv"
    write_dict_rows(path, rows)
    return path, rows


# ---------------------------------------------------------------------------
# FIGURE 2 -- two systems against BM25 in difference space
# ---------------------------------------------------------------------------

def figure_system_pair(
    data,
    out_dir,
    config_label=PAIR_CONFIG,
    sys_a=PAIR_SYSTEM_A,
    sys_b=PAIR_SYSTEM_B,
    base=BASE_SYSTEM,
):
    """Clean single-panel query-level comparison relative to BM25."""
    base_d = data[(config_label, base)]
    a_d = data[(config_label, sys_a)]
    b_d = data[(config_label, sys_b)]

    qids, base_scores, a_scores, b_scores = align_three(base_d, a_d, b_d)

    # Per-query advantages relative to BM25.
    dx = [a - b0 for a, b0 in zip(a_scores, base_scores)]
    dy = [b - b0 for b, b0 in zip(b_scores, base_scores)]

    # Mark queries for which all three systems score exactly zero.
    all_zero = [
        abs(b0) <= ZERO and abs(a) <= ZERO and abs(b) <= ZERO
        for b0, a, b in zip(base_scores, a_scores, b_scores)
    ]
    n_all_zero = sum(all_zero)

    # Displayed correlation excludes those common-zero queries.
    x_nz = [x for x, z in zip(dx, all_zero) if not z]
    y_nz = [y for y, z in zip(dy, all_zero) if not z]
    r_nz = pearson(x_nz, y_nz)
    rho_nz = spearman(x_nz, y_nz)

    # Concrete quadrant counts, saved to the report.
    both_better = sum(x > ZERO and y > ZERO for x, y in zip(dx, dy))
    both_worse = sum(x < -ZERO and y < -ZERO for x, y in zip(dx, dy))
    x_only = sum(x > ZERO and y < -ZERO for x, y in zip(dx, dy))
    y_only = sum(x < -ZERO and y > ZERO for x, y in zip(dx, dy))
    ties_or_axes = len(qids) - both_better - both_worse - x_only - y_only

    fig, ax = plt.subplots(figsize=(LNCS_WIDTH_IN * 0.72, 3.1))

    ax.scatter(x_nz, y_nz, s=7, alpha=0.40, linewidths=0, zorder=3,
               color="#1f4e79")

    if n_all_zero:
        ax.scatter([0], [0], s=26, marker="x", linewidths=1.0, zorder=5,
                   color="#c0392b",
                   label="{} common-zero queries".format(n_all_zero))

    ax.axhline(0, linewidth=0.6, alpha=0.65, color="k", zorder=1)
    ax.axvline(0, linewidth=0.6, alpha=0.65, color="k", zorder=1)

    lim = max(
        max((abs(v) for v in dx), default=0.0),
        max((abs(v) for v in dy), default=0.0),
    )
    lim = max(lim * 1.04, 0.01)
    ax.plot([-lim, lim], [-lim, lim], ls="--", lw=0.7, color="#888888",
            zorder=2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    ax.set_xlabel("{} $-$ {}".format(sys_a, base), fontsize=7.5)
    ax.set_ylabel("{} $-$ {}".format(sys_b, base), fontsize=7.5)
    ax.text(0.03, 0.97, r"$r = {:.3f}$".format(r_nz),
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5)

    if n_all_zero:
        ax.legend(loc="lower right", fontsize=6.0, frameon=False,
                  handletextpad=0.4)

    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.18, linewidth=0.4)
    fig.tight_layout(pad=0.3)

    pdf = Path(out_dir) / "per_query_system_pair.pdf"
    png = pdf.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    pair_diffs = [a - b for a, b in zip(a_scores, b_scores)]
    m, hw, n = mean_ci(pair_diffs)

    stats = {
        "config": config_label,
        "n_common": len(qids),
        "system_x": sys_a,
        "system_y": sys_b,
        "base": base,
        "common_zero_queries": n_all_zero,
        "pearson_advantages_all": pearson(dx, dy),
        "pearson_advantages_nonzero": r_nz,
        "spearman_advantages_nonzero": rho_nz,
        "both_beat_bm25": both_better,
        "both_lose_to_bm25": both_worse,
        "{}_only_beats_bm25".format(sys_a): x_only,
        "{}_only_beats_bm25".format(sys_b): y_only,
        "ties_or_on_axes": ties_or_axes,
        "mean_{}_minus_{}".format(sys_a, sys_b): m,
        "ci_halfwidth": hw,
        "ci_low": m - hw if not math.isnan(hw) else float("nan"),
        "ci_high": m + hw if not math.isnan(hw) else float("nan"),
    }

    return pdf, stats


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_dict_rows(path, rows):
    if not rows:
        return
    keys = [k for k in rows[0].keys()
            if k not in ("x_nonzero", "y_nonzero")]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(out_dir, selected_rows, all_rows, pair_stats):
    lines = []
    A = lines.append

    A("PER-QUERY STABILITY ANALYSIS")
    A("=" * 78)
    A("")
    A("FIGURE 1: BM25 fixed, qrels construction varied")
    A("Each comparison is aligned by qid, never by TSV row position.")
    A("Queries scoring zero under both constructions are excluded from the")
    A("plotted cloud and from the reported r(nz).")
    A("")

    for row in selected_rows:
        A(
            "{:<24} n={:<4d} plotted={:<4d} zero-both={:<4d} "
            "r(all)={:>7.3f} r(nz)={:>7.3f} rho(nz)={:>7.3f} "
            "median residual={:.4f}".format(
                row["contrast"],
                row["n_common"],
                row["n_plotted"],
                row["both_zero"],
                row["pearson_all"],
                row["pearson_nonzero"],
                row["spearman_nonzero"],
                row["median_abs_residual_y"],
            )
        )
        A("  A: {}".format(row["construction_a"]))
        A("  B: {}".format(row["construction_b"]))

    A("")
    A("ALL 190 BM25 CONSTRUCTION PAIRS")
    finite = [r for r in all_rows if not math.isnan(r["pearson_nonzero"])]
    if finite:
        worst = min(finite, key=lambda r: r["pearson_nonzero"])
        best = max(finite, key=lambda r: r["pearson_nonzero"])
        A(
            "Lowest nonzero-query Pearson r: {:.3f} | {}  VS  {}".format(
                worst["pearson_nonzero"],
                worst["construction_a"],
                worst["construction_b"],
            )
        )
        A(
            "Highest nonzero-query Pearson r: {:.3f} | {}  VS  {}".format(
                best["pearson_nonzero"],
                best["construction_a"],
                best["construction_b"],
            )
        )

    A("")
    A("FIGURE 2: system pair against BM25")
    for k, v in pair_stats.items():
        A("{}: {}".format(k, v))

    A("")
    A("INTERPRETATION")
    A("- High r/rho and tight scatter around a fitted line support query-level")
    A("  stability, not merely stability of the mean.")
    A("- A large gap between r(all) and r(nz) means zero-score queries are")
    A("  contributing substantially to the apparent agreement.")
    A("- The marginal strips show how many queries sit near zero, which")
    A("  overlapping dots otherwise hide.")
    A("- Different qrels constructions need not share a numerical scale, so")
    A("  the fitted line is generally more appropriate than an identity line.")
    A("- If n_common is below the expected query universe, inspect missing qids;")
    A("  do not silently align files by row number.")

    path = Path(out_dir) / "per_query_stability_report.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if not PER_QUERY_DIR.is_dir():
        raise SystemExit("Per-query directory not found: {}".format(PER_QUERY_DIR))

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading all 20 configurations x 5 systems...")
    data, files = load_all_per_query(PER_QUERY_DIR)

    print("Creating Figure 1 (paper, four panels at LNCS width)...")
    fig1, selected_rows = figure_bm25_construction_stability(
        data, OUT_DIR, MAIN_PAIRS, ncols=2,
        stem="bm25_per_query_construction_stability",
        figsize=(LNCS_WIDTH_IN, 4.35), fontsize=6.4,
    )

    print("Creating the supplementary eight-panel version...")
    fig1s, _ = figure_bm25_construction_stability(
        data, OUT_DIR, SUPP_PAIRS, ncols=4,
        stem="bm25_per_query_construction_stability_supp",
        figsize=(9.6, 4.9), fontsize=7.0,
    )

    print("Computing all 190 BM25 construction-pair statistics...")
    all_csv, all_rows = all_pairwise_bm25_stats(data, OUT_DIR)

    print("Creating Figure 2: {} and {} relative to {}...".format(
        PAIR_SYSTEM_A, PAIR_SYSTEM_B, BASE_SYSTEM))
    fig2, pair_stats = figure_system_pair(data, OUT_DIR)

    report = write_report(OUT_DIR, selected_rows, all_rows, pair_stats)

    print("")
    print("WROTE:")
    for p in (fig1, fig1.with_suffix(".png"), fig1s,
              OUT_DIR / "per_query_construction_stats.csv",
              all_csv, fig2, fig2.with_suffix(".png"), report):
        print("  {}".format(p))


if __name__ == "__main__":
    main()