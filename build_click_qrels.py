from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import defaultdict


# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════


BASE = ("data")

# Change only this value for the rank-dependent capture: Sep, Feb, or Aug.
import os
CAPTURE = os.environ.get("FAE_CAPTURE", "Sep")
CAPTURE_IDS = {"Sep": "c1", "Feb": "c2", "Aug": "c3"}
if CAPTURE not in CAPTURE_IDS:
    raise ValueError("CAPTURE must be Sep, Feb, or Aug")
CAPTURE_ID = CAPTURE_IDS[CAPTURE]

LOG_PATH = "data/FaE_log/all-w36-all-filtered-with-sessions.csv"
QUERIES_PATH = "data/EF_System/530queries.tsv"
PROFILES_JSON = "data/FaE_profiles/all-profiles.json"

OUTPUT_PATH = "data/EF_System/qrels_session_rank.txt"
OUTPUT_STATS = "data/EF_System/qrels_weighted_stats.txt"

SERP_PATH = (BASE + "/EF_System/serp/serp_{}_trec.txt".format(CAPTURE))


OUT_DIR    = BASE + "/EF_System/qrels/"
OUT_STATS  = OUT_DIR + "qrels_construction_report_{}.txt".format(CAPTURE_ID)

OUT_FILES = {
    "binary":         OUT_DIR + "qrels_binary_{}.txt".format(CAPTURE_ID),
    "log_continuous": OUT_DIR + "qrels_log_continuous_{}.txt".format(CAPTURE_ID),
    "rank_frequency": OUT_DIR + "qrels_rank_frequency_{}.txt".format(CAPTURE_ID),
    "ips_weight_one": OUT_DIR + "qrels_ips_0.92_weight_one_{}.txt".format(CAPTURE_ID),
    "ips_deepest_plus_one": OUT_DIR +
        "qrels_ips_0.92_deepest_plus_one_{}.txt".format(CAPTURE_ID),
}


# "session" (recommended) | "raw"
COUNT_UNIT = "session"

# The ONLY parameter of the IPS scheme.  Must match the phi used for RBP
# and for the RBO consistency analysis.
PHI = 0.92

# Reported, not tuned: the permutation rate is printed for each of these so
# the choice of PHI can be argued from evidence.
PHI_GRID = (0.80, 0.90, 0.92, 0.95, 0.98)

# Rank-Frequency is retired; set True to keep it as a sensitivity run.
BUILD_RANK_FREQUENCY = True

# Queries to print a full worked table for.
WORKED_QIDS = []           # e.g. ["15", "32"]; empty -> the busiest queries
N_WORKED_QUERIES = 2

# Strict duplicate-query policy.  Do not pool the two sampled instances.
# Original 399 is present in all three captures, so retain only its evidence
# and relabel it as final qid 398.  Original 398 is discarded everywhere.
SOURCE_QID_TO_DROP = "398"
SOURCE_QID_TO_KEEP = "399"
FINAL_CANONICAL_QID = "398"

COL_SESSION, COL_ENTITY, COL_EVENT = 0, 1, 2
COL_QUERY, COL_PROFILE_URL = 5, 7
CLICK_EVENT, CLICK_ENTITY = "clickSearchResult", "profile"
PROFILE_ID_RE = re.compile(r"/profile/(\d+)")

GAIN_FMT = "{:.6f}"

# ════════════════════════════════════════════════════════════════════════════


def canonicalize(q):
    if q is None:
        return ""
    return re.sub(r"\s+", " ", str(q).strip().lower())


def exact_query_key(q):
    """Case-insensitive key that deliberately preserves internal spaces."""
    return "" if q is None else str(q).strip().lower()


def norm_qid(raw):
    q = str(raw).strip()
    if q.isdigit():
        q = str(int(q))
    return q


def select_source_qid(raw):
    """Drop original 398; retain original 399 under final label 398."""
    qid = norm_qid(raw)
    if qid == SOURCE_QID_TO_DROP:
        return None
    if qid == SOURCE_QID_TO_KEEP:
        return FINAL_CANONICAL_QID
    return qid


def extract_profile_key(url):
    if not url:
        return ""
    m = PROFILE_ID_RE.search(str(url))
    return m.group(1) if m else ""


def format_author_id(raw_id):
    try:
        return "AUT{:07d}".format(int(float(str(raw_id))))
    except (ValueError, TypeError):
        return "AUT{}".format(str(raw_id).zfill(7))


# ── the gain maps, isolated so they can be unit-tested ──────────────────────

def ips_weight(rank, phi=None):
    """Inverse examination propensity under the geometric user model.

    theta_r = phi^(r-1), so w(r) = 1 / phi^(r-1).  An expert with no
    captured rank gets w = 1: its click count is retained without position
    correction, because no correction can be computed for it.
    """
    phi = PHI if phi is None else phi
    if rank is None:
        return 1.0
    return 1.0 / (phi ** (int(rank) - 1))


def effective_ips_rank(rank, deepest_serp_rank, unranked_policy):
    """Return the rank used by IPS and whether a fallback was necessary.

    Known ranks are always preserved. For an unknown rank, weight_one uses
    no positional correction, whereas deepest_plus_one assigns one rank
    below the deepest displayed result captured for that query. If that
    query has no captured results, deepest_plus_one falls back to weight 1.
    """
    if rank is not None:
        return int(rank), False
    if unranked_policy == "weight_one":
        return None, False
    if unranked_policy == "deepest_plus_one":
        if deepest_serp_rank is None:
            return None, True
        return int(deepest_serp_rank) + 1, False
    raise ValueError("unknown unranked IPS policy: {}".format(
        unranked_policy))


def query_gains(counts, ranks, scheme, phi=None):
    """Gains for ONE query.

    counts : expert -> click (or session) count
    ranks  : expert -> displayed rank, may be missing entries
    scheme : one of the four names

    Returns (gains, n_no_rank, n_no_depth_fallback).
    """
    if not counts:
        return {}, 0, 0

    if scheme == "binary":
        return {e: 1.0 for e in counts}, 0, 0

    if scheme == "log_continuous":
        cmax = max(counts.values())
        denom = math.log(1.0 + cmax)
        return ({e: math.log(1.0 + c) / denom for e, c in counts.items()}
                if denom > 0 else {e: 1.0 for e in counts}), 0, 0

    if scheme == "rank_frequency":
        distinct = sorted(set(counts.values()), reverse=True)
        rho = {c: i + 1 for i, c in enumerate(distinct)}
        m = len(distinct)
        return ({e: (m - rho[c] + 1) / float(m)
                 for e, c in counts.items()}, 0, 0)

    if scheme in ("ips_weight_one", "ips_deepest_plus_one"):
        policy = ("weight_one" if scheme == "ips_weight_one"
                  else "deepest_plus_one")
        deepest = max(ranks.values()) if ranks else None
        raw, n_no_rank, n_fallback = {}, 0, 0
        for e, c in counts.items():
            r = ranks.get(e)
            if r is None:
                n_no_rank += 1
            effective_rank, fell_back = effective_ips_rank(
                r, deepest, policy)
            n_fallback += int(fell_back)
            raw[e] = c * ips_weight(effective_rank, phi)
        mx = max(raw.values())
        return ({e: v / mx for e, v in raw.items()},
                n_no_rank, n_fallback)

    raise ValueError("unknown scheme: {}".format(scheme))


# ── self-test ───────────────────────────────────────────────────────────────

def self_test():
    out, state = [], {"ok": True}

    def check(name, got, want, tol=1e-6):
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

    out.append("")
    out.append("1. the geometric user model, phi = 0.8")
    check("w(1) = 1", ips_weight(1, 0.8), 1.0)
    check("w(2) = 1.25", ips_weight(2, 0.8), 1.25)
    check("w(3) = 1.5625", ips_weight(3, 0.8), 1.5625)
    out.append("      Weight identity: 5 clicks at depth 1 should equal")
    out.append("      4 at depth 2 and 3.2 at depth 3")
    check("5 * w(1) = 4 * w(2)", 5 * ips_weight(1, 0.8),
          4 * ips_weight(2, 0.8))
    check("5 * w(1) = 3.2 * w(3)", 5 * ips_weight(1, 0.8),
          3.2 * ips_weight(3, 0.8))

    out.append("")
    out.append("2. an unranked expert keeps its clicks, uncorrected")
    check("w = 1 when the rank is unknown", ips_weight(None, 0.8), 1.0)
    g, n, fb = query_gains({"A": 10, "B": 10}, {"A": 5},
                           "ips_weight_one", phi=0.92)
    check("both experts are still judged", sorted(g), ["A", "B"])
    check("the unranked one is counted", n, 1)
    check("weight-one needs no fallback", fb, 0)
    check("and is graded BELOW an equal-click ranked one",
          g["B"] < g["A"], True)
    out.append("      That asymmetry is the price of keeping the judged set")
    out.append("      shared across schemes: an unranked expert receives the")
    out.append("      smallest weight available, and those experts are")
    out.append("      plausibly the ones that were ranked deep before the")
    out.append("      SERPs drifted.  State it as a limitation.")

    g2, n2, fb2 = query_gains({"A": 10, "B": 10}, {"A": 5},
                              "ips_deepest_plus_one", phi=0.92)
    check("Option 2 gives the unranked expert effective rank 6",
          g2["B"], 1.0)
    check("Option 2 leaves rank-5 expert at phi after normalisation",
          g2["A"], 0.92)
    check("Option 2 counts the same unranked expert", n2, 1)
    check("Option 2 needs no fallback when the SERP has a depth", fb2, 0)
    _, _, fb3 = query_gains({"Z": 1}, {}, "ips_deepest_plus_one",
                            phi=0.92)
    check("empty SERP falls back to weight 1", fb3, 1)

    out.append("")
    out.append("3. phi alone fixes the ceiling: w(50) = 1/phi^49")
    for p in (0.80, 0.90, 0.95, 0.98):
        out.append("      phi={:<5} w(50) = {:>10,.1f}".format(
            p, ips_weight(50, p)))
    check("phi = 0.8 gives a ceiling above fifty thousand",
          ips_weight(50, 0.8) > 50000, True)
    check("phi = 0.95 gives about 12", ips_weight(50, 0.95), 12.3, 0.1)

    out.append("")
    out.append("4. what that ceiling means for the ordering")
    out.append("   five clicks at rank 1 against two clicks at rank 24")
    counts, ranks = {"deep": 2, "shallow": 5}, {"deep": 24, "shallow": 1}
    for p in PHI_GRID:
        g, _, _ = query_gains(counts, ranks, "ips_weight_one", phi=p)
        out.append("      phi={:<5} shallow {:.4f}  deep {:.4f}   {}".format(
            p, g["shallow"], g["deep"],
            "PERMUTED" if g["deep"] > g["shallow"] else "order preserved"))
    g80, _, _ = query_gains(counts, ranks, "ips_weight_one", phi=0.80)
    g98, _, _ = query_gains(counts, ranks, "ips_weight_one", phi=0.98)
    check("phi = 0.80 permutes them", g80["deep"] > g80["shallow"], True)
    check("phi = 0.98 does not", g98["shallow"] > g98["deep"], True)
    breakeven = (2.0 / 5.0) ** (1.0 / 23.0)
    out.append("      break-even phi for THIS pair : {:.4f}".format(breakeven))
    check("break-even lies above 0.95", breakeven > 0.95, True)
    out.append("      Permutation is not by itself a fault: a position")
    out.append("      correction exists so that some deep clicks outrank")
    out.append("      some shallow ones.  What matters is that the rate is a")
    out.append("      stated consequence of a stated phi.")

    out.append("")
    out.append("5. the Rank-Frequency anomalies, kept as executable evidence")
    g_a, _, _ = query_gains({"X": 28, "Y": 27}, {}, "rank_frequency")
    g_b, _, _ = query_gains({"X": 28, "Y": 1}, {}, "rank_frequency")
    check("28 vs 27 gives (1.0, 0.5)", sorted(g_a.values()), [0.5, 1.0])
    check("28 vs 1 gives the same", sorted(g_b.values()), [0.5, 1.0])
    g_c, _, _ = query_gains({"X": 9, "Y": 1, "Z": 1}, {}, "rank_frequency")
    g_d, _, _ = query_gains({"X": 9, "W": 2, "Y": 1, "Z": 1}, {},
                         "rank_frequency")
    check("adding a THIRD expert changes Y's grade, though Y's clicks did"
          " not", abs(g_c["Y"] - g_d["Y"]) > 1e-9, True)

    out.append("")
    out.append("6. Log-Continuous keeps magnitude, as claimed in the report")
    g, _, _ = query_gains({"A": 9, "B": 1, "C": 1}, {}, "log_continuous")
    check("(9,1,1) -> 0.301 for the singletons", g["B"], 0.30103, 1e-4)
    g, _, _ = query_gains({"A": 5, "B": 3, "C": 3}, {}, "log_continuous")
    check("(5,3,3) -> 0.7737", g["B"], 0.77370, 1e-4)

    out.append("")
    out.append("ALL PASS" if state["ok"]
               else "FAILURES PRESENT -- do not use the output")
    return state["ok"], "\n".join(out)


# ── loaders ─────────────────────────────────────────────────────────────────

def load_queries(path):
    """Load query text without collapsing the two duplicate instances."""
    exact_to_source = {}
    canonical_to_sources = defaultdict(set)
    id_to_text = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) >= 2:
                source_qid = norm_qid(parts[0])
                text = parts[1].strip()
                exact_to_source[exact_query_key(text)] = source_qid
                canonical_to_sources[canonicalize(text)].add(source_qid)
                final_qid = select_source_qid(source_qid)
                if final_qid is not None:
                    id_to_text[final_qid] = canonicalize(text)
    print("Loaded {:,} query rows; strict policy: discard source {}, keep "
          "source {} as final {}".format(
              len(exact_to_source), SOURCE_QID_TO_DROP,
              SOURCE_QID_TO_KEEP, FINAL_CANONICAL_QID))
    return exact_to_source, canonical_to_sources, id_to_text


def resolve_click_qid(text, exact_to_source, canonical_to_sources):
    """Resolve click query text without guessing between 398 and 399."""
    source_qid = exact_to_source.get(exact_query_key(text))
    if source_qid is None:
        candidates = canonical_to_sources.get(canonicalize(text), set())
        if len(candidates) != 1:
            return None, "ambiguous" if candidates else "unknown"
        source_qid = next(iter(candidates))
    final_qid = select_source_qid(source_qid)
    if final_qid is None:
        return None, "discarded_source_398"
    return final_qid, "kept"


def load_profile_url_map(path):
    def decode(raw):
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except Exception:
                return {}
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        data = json.loads(raw)
        profiles = data if isinstance(data, list) else list(data.values())[0]
    except Exception:
        profiles = []
    url_map = {}
    for p in profiles:
        contents = decode(p.get("contents", {}))
        raw_id = p.get("id") or contents.get("id")
        key = extract_profile_key(contents.get("fae_profile_url", ""))
        if key and raw_id:
            url_map[key] = format_author_id(raw_id)
    print("Loaded {:,} profile URL -> AUT mappings".format(len(url_map)))
    return url_map


def load_serp_ranks(path):
    """Load already-canonical SERP ranks; reject any surviving qid 399."""
    ranks = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.split()
            if len(parts) < 4:
                continue
            qid = norm_qid(parts[0])
            if qid == SOURCE_QID_TO_KEEP:
                raise ValueError(
                    "SERP contains qid 399. Recreate it with the strict "
                    "converter before building qrels."
                )
            eid = parts[2].strip()
            try:
                rank = int(parts[3])
            except ValueError:
                continue
            if eid in ranks[qid]:
                raise ValueError("Duplicate SERP expert at line {}: qid {}, "
                                 "expert {}".format(line_no, qid, eid))
            ranks[qid][eid] = rank
    if SOURCE_QID_TO_KEEP in ranks:
        raise AssertionError("qid 399 survived SERP loading")
    if FINAL_CANONICAL_QID not in ranks:
        raise AssertionError("final qid 398 is absent from the SERP")
    n_pairs = sum(len(experts) for experts in ranks.values())
    print("Loaded {:,} canonical (query, expert) displayed ranks; qid 399 "
          "absent".format(n_pairs))
    return {q: dict(v) for q, v in ranks.items()}


def parse_clicks(path, exact_to_source, canonical_to_sources, url_map):
    raw_counts = defaultdict(int)
    session_sets = defaultdict(set)
    n_total = n_click = n_valid = 0
    n_unknown_query = n_ambiguous_query = n_discarded_398 = 0
    n_unknown_expert = 0

    with open(path, "r", encoding="utf-8", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        delim = "\t" if "\t" in sample else ","
        for row in csv.reader(f, delimiter=delim):
            n_total += 1
            if len(row) <= COL_PROFILE_URL:
                continue
            if row[COL_EVENT].strip() != CLICK_EVENT:
                continue
            if row[COL_ENTITY].strip() != CLICK_ENTITY:
                continue
            n_click += 1
            qid, qstatus = resolve_click_qid(
                row[COL_QUERY], exact_to_source, canonical_to_sources)
            if not qid:
                if qstatus == "discarded_source_398":
                    n_discarded_398 += 1
                elif qstatus == "ambiguous":
                    n_ambiguous_query += 1
                else:
                    n_unknown_query += 1
                continue
            eid = url_map.get(extract_profile_key(row[COL_PROFILE_URL]))
            if not eid:
                n_unknown_expert += 1
                continue
            raw_counts[(qid, eid)] += 1
            session_sets[(qid, eid)].add(row[COL_SESSION].strip())
            n_valid += 1

    if COUNT_UNIT == "raw":
        counts = dict(raw_counts)
    elif COUNT_UNIT == "session":
        counts = {p: len(s) for p, s in session_sets.items()}
    else:
        raise ValueError("COUNT_UNIT must be 'raw' or 'session'")

    stats = {"rows": n_total, "click_events": n_click, "valid": n_valid,
             "unknown_query": n_unknown_query,
             "ambiguous_query": n_ambiguous_query,
             "discarded_source_398": n_discarded_398,
             "unknown_expert": n_unknown_expert,
             "pairs": len(counts),
             "queries": len({q for (q, _) in counts})}
    return counts, stats


# ── main ────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ok, report = self_test()
    print(report + "\n")
    if not ok:
        sys.exit("Self-test failed; the gain maps are wrong.")

    exact_to_source, canonical_to_sources, id_to_text = load_queries(
        QUERIES_PATH)
    url_map = load_profile_url_map(PROFILES_JSON)
    serp_ranks = load_serp_ranks(SERP_PATH)
    counts, cstats = parse_clicks(
        LOG_PATH, exact_to_source, canonical_to_sources, url_map)

    print()
    print("Log rows total       : {:,}".format(cstats["rows"]))
    print("Profile click events : {:,}".format(cstats["click_events"]))
    print("Valid click events   : {:,}".format(cstats["valid"]))
    print("Unknown query        : {:,}".format(cstats["unknown_query"]))
    print("Ambiguous query      : {:,}".format(cstats["ambiguous_query"]))
    print("Discarded source 398 : {:,}".format(
        cstats["discarded_source_398"]))
    print("Unknown expert       : {:,}".format(cstats["unknown_expert"]))
    print("Count unit           : {}".format(COUNT_UNIT))
    print("Unique q-e pairs     : {:,}".format(cstats["pairs"]))
    print("Queries with clicks  : {:,}".format(cstats["queries"]))

    by_query = defaultdict(dict)
    for (qid, eid), c in counts.items():
        by_query[qid][eid] = c

    schemes = ["binary", "log_continuous", "ips_weight_one",
               "ips_deepest_plus_one"]
    if BUILD_RANK_FREQUENCY:
        schemes.insert(2, "rank_frequency")

    tables = {s: {} for s in schemes}
    ips_stats = {
        "ips_weight_one": {"no_rank": 0, "fallback": 0},
        "ips_deepest_plus_one": {"no_rank": 0, "fallback": 0},
    }
    for qid, ec in by_query.items():
        rk = serp_ranks.get(qid, {})
        for s in schemes:
            g, n_nr, n_fb = query_gains(ec, rk, s)
            if g:
                tables[s][qid] = g
            if s in ips_stats:
                ips_stats[s]["no_rank"] += n_nr
                ips_stats[s]["fallback"] += n_fb

    for scheme, table in tables.items():
        if SOURCE_QID_TO_KEEP in table:
            raise AssertionError("qid 399 survived in {} qrels".format(scheme))
        if FINAL_CANONICAL_QID not in table:
            raise AssertionError("final qid 398 is absent from {} qrels".format(
                scheme))

    for s in schemes:
        path, n = OUT_FILES[s], 0
        with open(path, "w", encoding="utf-8") as f:
            for qid in sorted(tables[s],
                              key=lambda q: int(q) if q.isdigit() else 0):
                for e in sorted(tables[s][qid],
                                key=lambda x: (-tables[s][qid][x], x)):
                    f.write("{} 0 {} {}\n".format(
                        qid, e, GAIN_FMT.format(tables[s][qid][e])))
                    n += 1
        print("{:<16} -> {} ({:,} entries)".format(s, path, n))

    # deepest captured rank, which is what sets the weight ceiling
    max_rank = max((r for m in serp_ranks.values() for r in m.values()),
                   default=1)

    d, A = [], None
    A = d.append
    A("QRELS CONSTRUCTION REPORT")
    A("=" * 74)
    A("  CAPTURE              : {} ({})".format(CAPTURE, CAPTURE_ID))
    A("  COUNT_UNIT           : {}".format(COUNT_UNIT))
    A("  PHI                  : {}   (the only parameter of the IPS scheme)"
      .format(PHI))
    A("  deepest capture rank : {}".format(max_rank))
    A("  implied weight ceiling: w({}) = {:,.1f}".format(
        max_rank, ips_weight(max_rank)))
    A("      With no separate clipping parameter, phi alone fixes how much")
    A("      a deep click may be worth.  That is the commitment; it is made")
    A("      once, in the same place phi is justified for RBP.")
    A("  unranked clicked experts: both policies built")
    A("    Option 1: weight 1 (no positional assumption)")
    A("    Option 2: rank = deepest captured rank for that query + 1")
    A("  Rank-Frequency       : {}".format(
        "built (sensitivity)" if BUILD_RANK_FREQUENCY else "RETIRED"))
    A("")

    A("Effect of the two unranked-rank policies")
    A("-" * 74)
    t1 = tables["ips_weight_one"]
    t2 = tables["ips_deepest_plus_one"]
    changed_grade = changed_top = compared_queries = 0
    max_grade_change = 0.0
    for qid in sorted(set(t1) & set(t2)):
        experts = set(t1[qid]) & set(t2[qid])
        if not experts:
            continue
        compared_queries += 1
        for e in experts:
            delta = abs(t1[qid][e] - t2[qid][e])
            max_grade_change = max(max_grade_change, delta)
            if delta > 0.5e-6:
                changed_grade += 1
        m1 = max(t1[qid].values())
        m2 = max(t2[qid].values())
        tops1 = {e for e, v in t1[qid].items() if abs(v - m1) <= 1e-12}
        tops2 = {e for e, v in t2[qid].items() if abs(v - m2) <= 1e-12}
        if tops1 != tops2:
            changed_top += 1
    A("  queries compared                     : {:,}".format(
        compared_queries))
    A("  pairs whose rounded gain changes     : {:,}".format(
        changed_grade))
    A("  queries whose set of top experts changes: {:,} ({:.1%})".format(
        changed_top, changed_top / float(compared_queries or 1)))
    A("  maximum absolute gain change         : {:.6f}".format(
        max_grade_change))
    A("      These figures measure sensitivity to the missing-rank")
    A("      assumption; they do not establish which assumption is true.")
    A("")
    A("Clicks")
    A("-" * 74)
    A("  valid click events                   : {:,}".format(cstats["valid"]))
    A("  clicks with no expert mapping        : {:,}".format(
        cstats["unknown_expert"]))
    A("  unique (query, expert) pairs         : {:,}".format(cstats["pairs"]))
    A("  queries with at least one click      : {:,}".format(
        cstats["queries"]))
    A("")
    A("Displayed ranks")
    A("-" * 74)
    A("  clicked pairs with no captured rank  : {:,} ({:.1%})".format(
        ips_stats["ips_weight_one"]["no_rank"],
        ips_stats["ips_weight_one"]["no_rank"] /
        float(cstats["pairs"] or 1)))
    A("      The expert was clicked for the query but does not appear in")
    A("      the captured SERP, because the SERPs were recaptured after the")
    A("      logging window. Option 1 retains their click count without a")
    A("      position correction. Option 2 assumes only that they were below")
    A("      the deepest captured result for that query. Neither is an")
    A("      observed historical rank; the two outputs are sensitivity runs.")
    A("  Option-2 empty-SERP fallbacks         : {:,}".format(
        ips_stats["ips_deepest_plus_one"]["fallback"]))
    A("")
    A("Judged set, per scheme")
    A("-" * 74)
    judged = {s: set((q, e) for q in tables[s] for e in tables[s][q])
              for s in schemes}
    for s in schemes:
        A("  {:<16} {:>8,} pairs  {:>4} queries".format(
            s, len(judged[s]), len(tables[s])))
    A("")
    A("Shared judged set")
    A("-" * 74)
    base = judged["binary"]
    if all(judged[s] == base for s in schemes):
        A("  ALL SCHEMES JUDGE THE SAME {:,} PAIRS.".format(len(base)))
        A("  Every column of every results table shares a denominator, and")
        A("  the preference scheme must be held to the same standard.")
    else:
        A("  THE SCHEMES DISAGREE:")
        for s in schemes:
            miss, extra = base - judged[s], judged[s] - base
            if miss or extra:
                A("    {:<16} missing {:,}   extra {:,}".format(
                    s, len(miss), len(extra)))
        A("  Under the rules above a disagreement here is a bug.")
    A("")

    # ── phi estimated from the observed click depths ───────────────────────
    depth_sum = depth_n = 0
    for qid, ec in by_query.items():
        rk = serp_ranks.get(qid, {})
        for e, c in ec.items():
            r = rk.get(e)
            if r:
                depth_sum += r * c
                depth_n += c
    mean_depth = depth_sum / float(depth_n or 1)
    phi_hat = 1.0 - 1.0 / mean_depth if mean_depth > 1 else 0.0

    A("Evidence for the choice of phi")
    A("-" * 74)
    A("  mean clicked depth (matched clicks)  : {:.2f}".format(mean_depth))
    A("  geometric MLE, phi_hat = 1 - 1/mean  : {:.4f}".format(phi_hat))
    A("      A geometric model predicts a mean examined depth of 1/(1-phi),")
    A("      so phi = 0.80 predicts 5.0 and phi = 0.95 predicts 20.0.")
    A("      The observed mean clicked depth is {:.2f}.".format(mean_depth))
    A("      Two biases push phi_hat DOWN: clicks are shallower than")
    A("      examinations because shallow results are also better, and the")
    A("      capture truncates the tail.  phi_hat is therefore a floor on")
    A("      persistence, and using it directly over-corrects.  That is an")
    A("      argument for taking phi at or above phi_hat, and it can be made")
    A("      out loud rather than defended as a preference.")
    A("")
    A("Permutation rate over the whole collection")
    A("-" * 74)
    A("  Share of queries where the most-clicked expert is NOT the highest")
    A("  graded.  The progress report quotes 57.2% for the old c * r")
    A("  formula; that is the number to beat.")
    A("")
    A("  {:<8}{:>14}{:>14}{:>16}".format(
        "phi", "w(deepest)", "permuted", "queries scored"))
    for p in PHI_GRID:
        n_perm = n_q = 0
        for qid, ec in by_query.items():
            if len(ec) < 2:
                continue
            g, _, _ = query_gains(ec, serp_ranks.get(qid, {}),
                                  "ips_weight_one", phi=p)
            if not g:
                continue
            n_q += 1
            best = max(g, key=lambda e: g[e])
            if ec[best] < max(ec.values()):
                n_perm += 1
        A("  {:<8}{:>14,.1f}{:>13.1%}{:>16,}".format(
            p, ips_weight(max_rank, p), n_perm / float(n_q or 1), n_q))
    A("")
    A("  A permutation rate is not required to be zero: a position")
    A("  correction exists precisely so that some deep clicks outrank some")
    A("  shallow ones.  What is required is that the rate be a stated")
    A("  consequence of a stated phi.")
    A("")

    # ── worked queries ─────────────────────────────────────────────────────
    worked = [q for q in WORKED_QIDS if q in by_query]
    if not worked:
        worked = sorted(by_query,
                        key=lambda q: -len(by_query[q]))[:N_WORKED_QUERIES]

    A("Worked queries at phi = {}".format(PHI))
    A("-" * 74)
    for qid in worked:
        ec = by_query[qid]
        rk = serp_ranks.get(qid, {})
        g, _, _ = query_gains(ec, rk, "ips_weight_one")
        g2, _, _ = query_gains(ec, rk, "ips_deepest_plus_one")
        gl, _, _ = query_gains(ec, rk, "log_continuous")
        top = sorted(ec, key=lambda e: (-ec[e], rk.get(e, 10 ** 6)))[:8]
        A("  Query {} \"{}\"".format(qid, id_to_text.get(qid, "")))
        A("    {:<12} {:>6} {:>6} {:>8} {:>9} {:>9}".format(
            "expert", "clicks", "rank", "w", "g_ips1", "g_ips2"))
        for e in top:
            r = rk.get(e)
            A("    {:<12} {:>6} {:>6} {:>8} {:>9} {:>9}".format(
                e, ec[e], r if r else "-",
                "{:.2f}".format(ips_weight(r)),
                "{:.4f}".format(g[e]), "{:.4f}".format(g2[e])))
        best = max(g, key=lambda e: g[e])
        most = max(ec, key=lambda e: ec[e])
        A("      highest grade: {} ({} clicks, rank {}); most clicked: {} "
          "({} clicks){}".format(
              best, ec[best], rk.get(best, "-"), most, ec[most],
              "   <- PERMUTED" if ec[best] < ec[most] else ""))
        A("")

    text = "\n".join(d) + "\n"
    with open(OUT_STATS, "w", encoding="utf-8") as f:
        f.write(report + "\n\n" + text)
    print()
    print(text)
    print("report -> {}".format(OUT_STATS))
    print()
    print("!" * 70)
    print("These files carry FLOAT gains.  Do not pass them to trec_eval or")
    print("pytrec_eval, which parse integer relevance only.  Use the")
    print("float-aware nDCG/RBP implementation.")
    print("!" * 70)


if __name__ == "__main__":
    main()
