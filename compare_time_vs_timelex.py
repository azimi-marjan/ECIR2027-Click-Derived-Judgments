from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


# ============================================================================
# CONFIGURATION -- EDIT ONLY THIS SECTION
# ============================================================================

BASE = Path(
    "data/EF_System"
)

QUERY_FILE = BASE / "530queries.tsv"
OUTPUT_DIR = BASE / "session_policy_comparison"

CAPTURES = ("c1", "c2", "c3")
SYSTEMS = ("bm25_best", "colbert_best", "bgem3_best", "sbert_best", "specter_best")
METRICS = ("ndcg@10", "rbp", "map")

# Keep these two families in different directories or use distinct filenames.
# Do not allow the time+lexical build to overwrite the time-only qrels.
QREL_TIME = {
    c: BASE / "qrels" / f"qrels_preference_zero_clicked_{c}.txt"
    for c in CAPTURES
}
QREL_TIMELEX = {
    c: BASE / "qrels" / f"qrels_preference_zero_clicke_timelex_{c}.txt"
    for c in CAPTURES
}

# Eval_all.py writes one TSV for each (system, qrels) combination.
# Change these templates only if your actual filenames differ.
PER_QUERY_TIME = {
    (system, c): BASE / "eval_out" / "per_query" /
                 f"{system}__Preference_{c}.tsv"
    for system in SYSTEMS for c in CAPTURES
}
PER_QUERY_TIMELEX = {
    (system, c): BASE / "eval_out" / "per_query" /
                 f"{system}__Preference_timelex_{c}.tsv"
    for system in SYSTEMS for c in CAPTURES
}

POSITIVE_EPS = 1e-12
GRADE_TIE_TOL = 1e-9
SCORE_CHANGE_TOL = 1e-12

# Established duplicate-query policy:
# discard original qid 398; retain original qid 399, renamed to final qid 398.
DISCARD_SOURCE_QID = "398"
RENAME_SOURCE_QID = {"399": "398"}


# ============================================================================
# GENERAL HELPERS
# ============================================================================

def qid_sort_key(qid: str):
    return (0, int(qid)) if qid.isdigit() else (1, qid)


def final_qid(source_qid: str) -> str | None:
    qid = str(source_qid).strip()
    if qid == DISCARD_SOURCE_QID:
        return None
    return RENAME_SOURCE_QID.get(qid, qid)


def load_query_universe(path: Path) -> list[str]:
    qids = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            source = line.rstrip("\n").split("\t", 1)[0].strip()
            if line_no == 1 and source.lower() in {"qid", "query_id"}:
                continue
            qid = final_qid(source)
            if qid is not None:
                qids.append(qid)
    if len(qids) != len(set(qids)):
        raise ValueError("Duplicate final qids remain in the query universe")
    return sorted(qids, key=qid_sort_key)


def mean(values):
    return statistics.fmean(values) if values else math.nan


def pct(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else math.nan


def fmt(value, digits=4):
    return "NA" if math.isnan(value) else f"{value:.{digits}f}"


def ranks_with_average_ties(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        for pos in range(start, end):
            ranks[order[pos]] = average_rank
        start = end
    return ranks


def pearson(x, y):
    if len(x) < 2:
        return math.nan
    mx, my = mean(x), mean(y)
    numerator = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = sum((a - mx) ** 2 for a in x)
    dy = sum((b - my) ** 2 for b in y)
    if dx <= 0 or dy <= 0:
        return math.nan
    return numerator / math.sqrt(dx * dy)


def spearman(x, y):
    if len(x) < 2:
        return math.nan
    return pearson(ranks_with_average_ties(x), ranks_with_average_ties(y))


# ============================================================================
# PART 1: QRELS COMPARISON
# ============================================================================

def load_qrels(path: Path, allowed_qids: set[str]):
    """Return {(qid, expert): grade}; reject duplicates and unexpected qids."""
    result = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"{path}:{line_no}: expected 4 columns")
            qid, _iteration, expert, grade_text = parts
            if qid not in allowed_qids:
                raise ValueError(f"{path}:{line_no}: unexpected qid {qid}")
            key = (qid, expert)
            if key in result:
                raise ValueError(f"{path}:{line_no}: duplicate pair {key}")
            grade = float(grade_text)
            if not math.isfinite(grade) or grade < 0:
                raise ValueError(f"{path}:{line_no}: invalid grade {grade_text}")
            result[key] = grade
    return result


def positive_only(qrels):
    return {key: grade for key, grade in qrels.items() if grade > POSITIVE_EPS}


def top_sets(qrels):
    by_query = defaultdict(dict)
    for (qid, expert), grade in positive_only(qrels).items():
        by_query[qid][expert] = grade
    tops = {}
    for qid, experts in by_query.items():
        maximum = max(experts.values())
        tops[qid] = frozenset(
            expert for expert, grade in experts.items()
            if math.isclose(grade, maximum, rel_tol=0.0, abs_tol=GRADE_TIE_TOL)
        )
    return tops


def compare_qrels(capture, time_path, timelex_path, query_universe, detail_writer):
    allowed = set(query_universe)
    time_all = load_qrels(time_path, allowed)
    lex_all = load_qrels(timelex_path, allowed)
    time = positive_only(time_all)
    lex = positive_only(lex_all)

    time_keys, lex_keys = set(time), set(lex)
    shared = time_keys & lex_keys
    lost = time_keys - lex_keys       # positive only under time-only
    new = lex_keys - time_keys        # positive only under time+lexical

    for status, keys in (("shared", shared), ("lost", lost), ("new", new)):
        for qid, expert in sorted(keys, key=lambda z: (qid_sort_key(z[0]), z[1])):
            detail_writer.writerow({
                "capture": capture,
                "status": status,
                "qid": qid,
                "expert_id": expert,
                "time_grade": time.get((qid, expert), ""),
                "timelex_grade": lex.get((qid, expert), ""),
                "absolute_grade_change": (
                    abs(lex[(qid, expert)] - time[(qid, expert)])
                    if (qid, expert) in shared else ""
                ),
            })

    # Grade correlation is computed within each query over shared positive pairs.
    shared_by_qid = defaultdict(list)
    for qid, expert in shared:
        shared_by_qid[qid].append(expert)

    per_query_rho = []
    for qid, experts in shared_by_qid.items():
        if len(experts) < 2:
            continue
        x = [time[(qid, expert)] for expert in experts]
        y = [lex[(qid, expert)] for expert in experts]
        rho = spearman(x, y)
        if not math.isnan(rho):
            per_query_rho.append(rho)

    pooled_x = [time[key] for key in shared]
    pooled_y = [lex[key] for key in shared]

    time_tops, lex_tops = top_sets(time_all), top_sets(lex_all)
    comparable_top_qids = set(time_tops) & set(lex_tops)
    changed_top_qids = {
        qid for qid in comparable_top_qids if time_tops[qid] != lex_tops[qid]
    }

    # Also distinguish a complete replacement from a changed tie set that still
    # contains at least one common top expert.
    disjoint_top_qids = {
        qid for qid in comparable_top_qids
        if time_tops[qid].isdisjoint(lex_tops[qid])
    }

    return {
        "capture": capture,
        "time_positive_pairs": len(time_keys),
        "timelex_positive_pairs": len(lex_keys),
        "shared_positive_pairs": len(shared),
        "lost_positive_pairs": len(lost),
        "lost_pct_of_time": pct(len(lost), len(time_keys)),
        "new_positive_pairs": len(new),
        "new_pct_of_timelex": pct(len(new), len(lex_keys)),
        "jaccard_positive_sets": len(shared) / len(time_keys | lex_keys) if time_keys | lex_keys else math.nan,
        "shared_grade_pearson": pearson(pooled_x, pooled_y),
        "shared_grade_spearman": spearman(pooled_x, pooled_y),
        "queries_with_per_query_rho": len(per_query_rho),
        "mean_per_query_spearman": mean(per_query_rho),
        "median_per_query_spearman": statistics.median(per_query_rho) if per_query_rho else math.nan,
        "top_queries_compared": len(comparable_top_qids),
        "top_set_changed_queries": len(changed_top_qids),
        "top_set_changed_pct": pct(len(changed_top_qids), len(comparable_top_qids)),
        "top_completely_replaced_queries": len(disjoint_top_qids),
        "top_completely_replaced_pct": pct(len(disjoint_top_qids), len(comparable_top_qids)),
        "queries_positive_only_time": len(set(time_tops) - set(lex_tops)),
        "queries_positive_only_timelex": len(set(lex_tops) - set(time_tops)),
    }


# ============================================================================
# PART 2: PER-QUERY SYSTEM-SCORE COMPARISON
# ============================================================================

def load_per_query(path: Path, allowed_qids: set[str]):
    result = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "qid" not in reader.fieldnames:
            raise ValueError(f"{path}: missing qid column")
        missing = set(METRICS) - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing metric columns {sorted(missing)}")
        for line_no, row in enumerate(reader, 2):
            qid = row["qid"].strip()
            if qid not in allowed_qids:
                raise ValueError(f"{path}:{line_no}: unexpected qid {qid}")
            if qid in result:
                raise ValueError(f"{path}:{line_no}: duplicate qid {qid}")
            result[qid] = {metric: float(row[metric]) for metric in METRICS}
            if any(not math.isfinite(v) for v in result[qid].values()):
                raise ValueError(f"{path}:{line_no}: non-finite metric value")
    missing_qids = allowed_qids - set(result)
    if missing_qids:
        raise ValueError(
            f"{path}: missing {len(missing_qids)} evaluation qids. "
            "Export all 529 qids from Eval_all.py, including zero-score queries; "
            "do not silently compare only the intersection."
        )
    return result


def compare_scores(capture, system, time_path, timelex_path, query_universe,
                   detail_writer):
    allowed = set(query_universe)
    time = load_per_query(time_path, allowed)
    lex = load_per_query(timelex_path, allowed)
    shared_qids = sorted(set(time) & set(lex), key=qid_sort_key)
    output = []

    for metric in METRICS:
        differences = []
        abs_differences = []
        changed = increased = decreased = unchanged = 0

        for qid in shared_qids:
            old = time[qid][metric]
            new = lex[qid][metric]
            difference = new - old
            absolute = abs(difference)
            differences.append(difference)
            abs_differences.append(absolute)
            if absolute <= SCORE_CHANGE_TOL:
                direction = "unchanged"
                unchanged += 1
            elif difference > 0:
                direction = "increased"
                increased += 1
                changed += 1
            else:
                direction = "decreased"
                decreased += 1
                changed += 1

            detail_writer.writerow({
                "capture": capture,
                "system": system,
                "metric": metric,
                "qid": qid,
                "time_score": old,
                "timelex_score": new,
                "difference_timelex_minus_time": difference,
                "absolute_change": absolute,
                "direction": direction,
            })

        x = [time[qid][metric] for qid in shared_qids]
        y = [lex[qid][metric] for qid in shared_qids]
        output.append({
            "capture": capture,
            "system": system,
            "metric": metric,
            "time_qids": len(time),
            "timelex_qids": len(lex),
            "shared_qids": len(shared_qids),
            "qids_only_time": len(set(time) - set(lex)),
            "qids_only_timelex": len(set(lex) - set(time)),
            "changed_queries": changed,
            "changed_pct": pct(changed, len(shared_qids)),
            "increased_queries": increased,
            "increased_pct": pct(increased, len(shared_qids)),
            "decreased_queries": decreased,
            "decreased_pct": pct(decreased, len(shared_qids)),
            "unchanged_queries": unchanged,
            "mean_signed_change": mean(differences),
            "mean_absolute_change": mean(abs_differences),
            "median_absolute_change": statistics.median(abs_differences),
            "max_absolute_change": max(abs_differences),
            "score_pearson": pearson(x, y),
            "score_spearman": spearman(x, y),
        })
    return output


# ============================================================================
# OUTPUT
# ============================================================================

def require_files(paths):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        joined = "\n  ".join(missing)
        raise FileNotFoundError(
            "The following configured files do not exist. Edit the CONFIGURATION "
            f"section:\n  {joined}"
        )


def write_table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, qrel_rows, score_rows):
    with path.open("w", encoding="utf-8") as out:
        out.write("TIME-ONLY VS TIME+LEXICAL SESSION POLICY\n")
        out.write("=" * 78 + "\n\n")
        out.write("1. FINAL PREFERENCE QRELS\n")
        out.write("-" * 78 + "\n")
        out.write(
            "cap  time+  timelex+  shared  lost  new  set-J  "
            "mean rho  top changed  top replaced\n"
        )
        for r in qrel_rows:
            out.write(
                f"{r['capture']:<4} {r['time_positive_pairs']:>6,} "
                f"{r['timelex_positive_pairs']:>9,} "
                f"{r['shared_positive_pairs']:>7,} "
                f"{r['lost_positive_pairs']:>5,} "
                f"{r['new_positive_pairs']:>4,} "
                f"{r['jaccard_positive_sets']:>6.4f} "
                f"{fmt(r['mean_per_query_spearman']):>9} "
                f"{r['top_set_changed_queries']:>4,}/"
                f"{r['top_queries_compared']:<4,} "
                f"({fmt(r['top_set_changed_pct'], 1)}%) "
                f"{r['top_completely_replaced_queries']:>4,} "
                f"({fmt(r['top_completely_replaced_pct'], 1)}%)\n"
            )

        out.write("\nDefinitions:\n")
        out.write("  positive pair : grade > 0 (zero-grade entries are excluded)\n")
        out.write("  lost          : positive under time-only but not time+lexical\n")
        out.write("  new           : positive under time+lexical but not time-only\n")
        out.write("  mean rho      : mean per-query Spearman over >=2 shared pairs\n")
        out.write("  top changed   : the complete tie-aware top-expert set differs\n")
        out.write("  top replaced  : the two top-expert sets have no expert in common\n")

        out.write("\n2. PER-QUERY SYSTEM SCORES\n")
        out.write("-" * 78 + "\n")
        out.write(
            "cap system          metric    shared changed    median|d|  "
            "mean|d|    mean d     rho\n"
        )
        for r in score_rows:
            out.write(
                f"{r['capture']:<4} {r['system']:<15} {r['metric']:<9} "
                f"{r['shared_qids']:>6,} "
                f"{r['changed_queries']:>4,} ({fmt(r['changed_pct'], 1):>5}%) "
                f"{r['median_absolute_change']:>10.6f} "
                f"{r['mean_absolute_change']:>9.6f} "
                f"{r['mean_signed_change']:>9.6f} "
                f"{fmt(r['score_spearman']):>7}\n"
            )

        out.write("\nA query score counts as changed when |timelex - time| > ")
        out.write(f"{SCORE_CHANGE_TOL:g}. Missing qids are reported in the TSV summary.\n")


def main():
    query_universe = load_query_universe(QUERY_FILE)
    if len(query_universe) != 529:
        raise ValueError(
            f"Expected 529 final qids after the 398/399 policy; got {len(query_universe)}"
        )

    all_inputs = [QUERY_FILE]
    all_inputs.extend(QREL_TIME.values())
    all_inputs.extend(QREL_TIMELEX.values())
    all_inputs.extend(PER_QUERY_TIME.values())
    all_inputs.extend(PER_QUERY_TIMELEX.values())
    require_files(all_inputs)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    qrel_rows = []
    qrel_detail_path = OUTPUT_DIR / "qrel_pair_details.tsv"
    with qrel_detail_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["capture", "status", "qid", "expert_id", "time_grade",
                  "timelex_grade", "absolute_grade_change"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for capture in CAPTURES:
            qrel_rows.append(compare_qrels(
                capture, QREL_TIME[capture], QREL_TIMELEX[capture],
                query_universe, writer
            ))

    score_rows = []
    score_detail_path = OUTPUT_DIR / "per_query_score_details.tsv"
    with score_detail_path.open("w", encoding="utf-8", newline="") as handle:
        fields = ["capture", "system", "metric", "qid", "time_score",
                  "timelex_score", "difference_timelex_minus_time",
                  "absolute_change", "direction"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for capture in CAPTURES:
            for system in SYSTEMS:
                score_rows.extend(compare_scores(
                    capture, system,
                    PER_QUERY_TIME[(system, capture)],
                    PER_QUERY_TIMELEX[(system, capture)],
                    query_universe, writer
                ))

    write_table(OUTPUT_DIR / "qrel_comparison_summary.tsv", qrel_rows)
    write_table(OUTPUT_DIR / "per_query_score_summary.tsv", score_rows)
    report_path = OUTPUT_DIR / "time_vs_timelex_report.txt"
    write_report(report_path, qrel_rows, score_rows)

    print(report_path.read_text(encoding="utf-8"))
    print(f"\nDetailed outputs -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
