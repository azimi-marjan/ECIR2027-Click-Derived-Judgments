from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import defaultdict


# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

BASE = ("data")

LOG_PATH      = BASE + "/FaE_log/all-w36-all-filtered-with-sessions.csv"
QUERIES_PATH  = BASE + "/EF_System/530queries.tsv"
PROFILES_JSON = BASE + "/FaE_profiles/all-profiles.json"
SERP_CAPTURES = {
    "c1": BASE + "/EF_System/serp/serp_Sep_trec.txt",
    "c2": BASE + "/EF_System/serp/serp_Feb_trec.txt",
    "c3": BASE + "/EF_System/serp/serp_Aug_trec.txt",
}

OUTPUT_DIR = BASE + "/EF_System/pref"

# The examined set.
#   True   ranks 1 .. deepest click + 1   (primary)
#   False  ranks 1 .. deepest click       (strict cascade; sensitivity)
EXTENDED_PREFIX = True

# Sessions containing a click on an expert absent from the captured SERP.
#   "keep"  (primary)      use the matched clicks for the prefix; the
#                          unmatched clicks contribute 'norank' preferences
#   "drop"  (sensitivity)  discard the whole session
UNMATCHED_POLICY = "keep"

# ── the two new axes ────────────────────────────────────────────────────────

# A deliberately simple two-policy comparison.  Preference extraction is
# per-query in both; only the session boundary changes.
POLICY_GRID = [
    {"session": "time",    "aggregation": "per_query"}, # BASELINE
    {"session": "lexical", "aggregation": "per_query"},
]

# The policy every other policy is compared against in the cross-policy
# report.  Must be one of the tags produced by POLICY_GRID.
BASELINE_TAG = "time-perquery"

# ── synonymy ────────────────────────────────────────────────────────────────

# Phrase- or token-level aliases, applied before any token comparison.
# Keep this SMALL and report how often it fires: an alias table that fires
# a handful of times is not driving any result, and saying so is better
# than implying a lexicon did the work.
ALIASES = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "ir": "information retrieval",
    "hci": "human computer interaction",
    "cv": "computer vision",
    "iot": "internet of things",
    "vr": "virtual reality",
    "ar": "augmented reality",
}

STOPWORDS = {"a", "an", "and", "for", "in", "of", "on", "the", "to",
             "with", "or", "at", "by"}

# ── log parsing ─────────────────────────────────────────────────────────────

COL_SESSION, COL_ENTITY, COL_EVENT = 0, 1, 2
COL_QUERY, COL_PROFILE_URL = 5, 7
CLICK_EVENT, CLICK_ENTITY = "clickSearchResult", "profile"

# Set this from the event-type census that parse_log prints, then flip
# USE_SEARCH_EVENTS to True.  Zero-click queries break query continuity,
# so the partition is sharper with them than without.
SEARCH_EVENT = "search"
USE_SEARCH_EVENTS = True

PROFILE_ID_RE = re.compile(r"/profile/(\d+)")

N_EXAMPLE_QUERIES = 3

# Strict duplicate-topic policy:
#   * discard source/raw qid 398;
#   * retain source/raw qid 399;
#   * relabel retained 399 as final/canonical qid 398;
#   * never combine evidence belonging to the two source rows.
SOURCE_QID_TO_DROP = "398"
SOURCE_QID_TO_KEEP = "399"
FINAL_CANONICAL_QID = "398"

# ════════════════════════════════════════════════════════════════════════════

CATS = ("strong", "exam", "next", "norank")

# Labels whose positions are known, used for the against-the-logged-order
# diagnostic, to which a 'norank' pair cannot contribute.
POSITIONED = ("strong", "exam", "next")


def _primary_labels():
    labs = list(CATS)
    if not EXTENDED_PREFIX:
        labs.remove("next")
    if UNMATCHED_POLICY == "drop":
        labs.remove("norank")
    return tuple(labs)


PRIMARY_LABELS = _primary_labels()


def canonicalize(q):
    if q is None:
        return ""
    return re.sub(r"\s+", " ", str(q).strip().lower())


def clean_qid(raw):
    q = str(raw).strip()
    if q.isdigit():
        q = str(int(q))
    return q


def final_qid_from_source(raw):
    """Apply the strict policy while the source identity is still known."""
    qid = clean_qid(raw)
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


# ── query text: tokens, aliases, acronyms, similarity ───────────────────────

def norm_tokens(text):
    """Content tokens of a query, lowercased, stopwords removed."""
    return [t for t in re.findall(r"[a-z0-9]+", canonicalize(text))
            if t not in STOPWORDS]


def expand_tokens(text):
    """Token set after alias expansion.

    Returns (token_set, alias_fired).  A whole-phrase alias wins over
    token-level expansion, so "ai" maps to the full phrase rather than
    being left as a bare token.
    """
    c = canonicalize(text)
    if c in ALIASES:
        return set(norm_tokens(ALIASES[c])), True
    out, fired = set(), False
    for t in norm_tokens(c):
        if t in ALIASES:
            out.update(norm_tokens(ALIASES[t]))
            fired = True
        else:
            out.add(t)
    return out, fired


def acronym_match(text_a, text_b):
    """True when one query is the initialism of the other.

    Catches "ai" / "artificial intelligence" without needing the pair in
    the alias table, which is what makes the rule worth having: it
    generalises past whatever nine entries someone happened to write down.
    """
    def one_way(short, long_):
        return (len(short) == 1 and len(long_) >= 2 and len(short[0]) >= 2
                and short[0] == "".join(t[0] for t in long_))
    ta, tb = norm_tokens(text_a), norm_tokens(text_b)
    return one_way(ta, tb) or one_way(tb, ta)


def continues_session(q_prev, q_next, policy, stats=None):
    """Does q_next continue the sub-session that q_prev is in?"""
    if policy == "time":
        return True
    if acronym_match(q_prev, q_next):
        if stats is not None:
            stats["acronym_fired"] += 1
        return True
    s1, f1 = expand_tokens(q_prev)
    s2, f2 = expand_tokens(q_next)
    if (f1 or f2) and stats is not None:
        stats["alias_fired"] += 1
    if s1 == s2:
        return True
    if policy == "lexical":
        return len(s1 & s2) > 0
    raise ValueError("unknown session policy: {}".format(policy))


# ── the extraction rule, isolated so it can be unit-tested ──────────────────

def session_evidence(order, clicked, extended=None, use_norank=None):
    """All evidence from ONE unit.

    order      : expert ids indexed by true displayed rank minus one;
                 None marks an unmapped/missing profile at that rank
    clicked    : set of expert ids clicked in this unit
    extended   : include one position beyond the deepest click;
                 defaults to EXTENDED_PREFIX
    use_norank : let clicked experts with no captured rank express
                 directions; defaults to UNMATCHED_POLICY == "keep"

    Returns (prefs, coexam) where

      prefs  : set of (preferred, other, label), label in CATS
      coexam : dict {(x, y) with x < y: "pref" | "both_clk" | "both_skp"}
               over every unordered pair whose members were both examined.

    A unit contributes each pair once, however many times it clicked.
    """
    if extended is None:
        extended = EXTENDED_PREFIX
    if use_norank is None:
        use_norank = (UNMATCHED_POLICY == "keep")

    pos = {e: i + 1 for i, e in enumerate(order)}
    clicked_ranks = sorted(pos[e] for e in clicked if e in pos)
    unranked = sorted(e for e in clicked if e not in pos)

    # No matched click means no prefix, so nothing can be inferred even if
    # unmatched clicks exist: there is no set of skipped experts to compare
    # them against.
    if not clicked_ranks:
        return set(), {}

    deepest = clicked_ranks[-1]
    prefix_end = min(deepest + 1, len(order)) if extended else deepest
    # Keep true rank positions in `order`, but omit unavailable profiles from
    # comparisons.  This prevents a rank sequence such as 1,2,4 from being
    # compressed to 1,2,3.
    prefix = [e for e in order[:prefix_end] if e is not None]

    # THE RULE: every clicked expert beats every unclicked expert inside the
    # examined set.  The label records only WHERE the pair sat, and carries
    # no weight.
    prefs = set()
    for r_c in clicked_ranks:
        c = order[r_c - 1]
        for r_u in range(1, prefix_end + 1):
            u = order[r_u - 1]
            if u is None:
                continue
            if u in clicked:
                continue
            if r_u < r_c:
                label = "strong"
            elif r_u <= deepest:
                label = "exam"
            else:
                label = "next"
            prefs.add((c, u, label))

    # Clicked but unranked: the direction holds, the position does not.
    if use_norank and unranked:
        for r_u in range(1, prefix_end + 1):
            u = order[r_u - 1]
            if u is None:
                continue
            if u in clicked:
                continue
            for c in unranked:
                prefs.add((c, u, "norank"))

    # Co-examination, over the prefix and over the unranked clicks, which
    # were certainly examined because they were clicked.
    coexam = {}

    def record(x, y, cx, cy):
        if x is None or y is None:
            raise AssertionError(
                "Missing-profile placeholder entered a co-examination pair.")
        key = (x, y) if x < y else (y, x)
        if cx and cy:
            coexam[key] = "both_clk"
        elif not cx and not cy:
            coexam[key] = "both_skp"
        else:
            coexam[key] = "pref"

    for i in range(len(prefix)):
        for j in range(i + 1, len(prefix)):
            record(prefix[i], prefix[j],
                   prefix[i] in clicked, prefix[j] in clicked)

    if use_norank and unranked:
        for c in unranked:
            for x in prefix:
                record(c, x, True, x in clicked)
        for i in range(len(unranked)):
            for j in range(i + 1, len(unranked)):
                record(unranked[i], unranked[j], True, True)

    return prefs, coexam


# ── units: the part the two new axes control ────────────────────────────────

def policy_tag(policy):
    """Return time-perquery or timelex-perquery."""
    if policy.get("aggregation") != "per_query":
        raise ValueError("Only per-query aggregation is supported.")
    s = policy["session"]
    if s == "time":
        s_tag = "time"
    elif s == "lexical":
        s_tag = "timelex"
    else:
        raise ValueError("unknown session policy: {}".format(s))
    return "{}-perquery".format(s_tag)


def split_occurrences(occs, policy, stats=None):
    """Cut one log session's occurrence list into sub-sessions.

    occs : list of (query_canonical, set_of_clicked_experts), in log order,
           consecutive repeats of the same query already merged.
    """
    subs, cur = [], []
    for occ in occs:
        if not cur:
            cur = [occ]
            continue
        if continues_session(cur[-1][0], occ[0], policy, stats):
            cur.append(occ)
        else:
            subs.append(cur)
            cur = [occ]
    if cur:
        subs.append(cur)
    return subs


def group_occurrences(sub, aggregation):
    """Group a sub-session into one group per distinct query text."""
    if aggregation != "per_query":
        raise ValueError("Only per-query aggregation is supported.")
    texts = []
    for q, _ in sub:
        if q not in texts:
            texts.append(q)

    classes = [[t] for t in texts]

    members = {t: i for i, cls in enumerate(classes) for t in cls}
    groups = [[] for _ in classes]
    for occ in sub:
        groups[members[occ[0]]].append(occ)
    return classes, groups


def build_units(sessions, text_to_id, policy):
    """Build per-query click sets under one session-boundary policy."""
    s_pol, aggregation = policy["session"], policy["aggregation"]

    units = {}
    st = defaultdict(int)
    st["sessions"] = 0

    for sid, occs in sessions.items():
        st["sessions"] += 1
        st["occurrences"] += len(occs)
        # A query issued again after an intervening different query is the
        # only way the partition can bite without intent pooling.
        seen_once = set()
        for q, _ in occs:
            if q in seen_once:
                st["reissued_occurrences"] += 1
            seen_once.add(q)

        subs = split_occurrences(occs, s_pol, st)
        st["subsessions"] += len(subs)
        if len(subs) > 1:
            st["sessions_split"] += 1

        for si, sub in enumerate(subs):
            classes, groups = group_occurrences(sub, aggregation)
            st["units_total"] += len(groups)
            for gi, (cls, grp) in enumerate(zip(classes, groups)):
                if len(cls) > 1:
                    st["multi_query_classes"] += 1

                own = defaultdict(set)
                for q, experts in grp:
                    own[q] |= experts

                eval_members = [q for q in cls if q in text_to_id]
                if not eval_members:
                    continue
                for q in eval_members:
                    target_qid = text_to_id[q]
                    if own[q]:
                        units[((sid, si, gi), target_qid)] = set(own[q])

    return units, dict(st)


# ── loaders ─────────────────────────────────────────────────────────────────

def load_queries(path):
    text_to_id, id_to_text = {}, {}
    retained_sources = {}
    dropped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                cq = canonicalize(parts[1])
                source_qid = clean_qid(parts[0])
                qid = final_qid_from_source(source_qid)
                if qid is None:
                    dropped += 1
                    continue

                if cq in text_to_id:
                    raise ValueError(
                        "Canonical query text {!r} remains duplicated by source "
                        "qids {} and {}. Resolve it explicitly rather than "
                        "silently merging it.".format(
                            cq, retained_sources[cq], source_qid))
                if qid in id_to_text:
                    raise ValueError(
                        "Final qid {} is assigned to both {!r} and {!r}."
                        .format(qid, id_to_text[qid], cq))

                text_to_id[cq] = qid
                id_to_text[qid] = cq
                retained_sources[cq] = source_qid

    if dropped != 1:
        raise ValueError(
            "Expected exactly one source row with qid {}, found {}."
            .format(SOURCE_QID_TO_DROP, dropped))
    if FINAL_CANONICAL_QID not in id_to_text:
        raise ValueError(
            "Retained source qid {} was not loaded as final qid {}."
            .format(SOURCE_QID_TO_KEEP, FINAL_CANONICAL_QID))
    if SOURCE_QID_TO_KEEP in id_to_text:
        raise ValueError("Final qid 399 must not remain after canonicalisation.")

    print("Loaded {:,} canonical queries".format(len(text_to_id)))
    print("Strict qid policy: discarded source {}, retained source {} as final {}"
          .format(SOURCE_QID_TO_DROP, SOURCE_QID_TO_KEEP,
                  FINAL_CANONICAL_QID))
    return text_to_id, id_to_text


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


def load_serp(path):
    ranks = defaultdict(dict)
    ranks_seen = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, eid = clean_qid(parts[0]), parts[2]
            if qid == SOURCE_QID_TO_KEEP:
                raise ValueError(
                    "{} line {} contains final qid 399. Convert this SERP "
                    "with the strict policy first.".format(path, line_no))
            try:
                r = int(parts[3])
            except ValueError:
                continue
            if not 1 <= r <= 50:
                raise ValueError("{} line {} has rank {} outside 1..50."
                                 .format(path, line_no, r))
            if r in ranks_seen[qid] and ranks_seen[qid][r] != eid:
                raise ValueError(
                    "{} has two experts at qid {}, rank {}: {} and {}."
                    .format(path, qid, r, ranks_seen[qid][r], eid))
            ranks_seen[qid][r] = eid
            prev = ranks[qid].get(eid)
            if prev is None or r < prev:
                ranks[qid][eid] = r
    ordered = {}
    for qid, mapping in ranks.items():
        max_rank = max(mapping.values())
        slots = [None] * max_rank
        for eid, rank in mapping.items():
            slots[rank - 1] = eid
        ordered[qid] = slots
    print("Loaded SERPs for {:,} queries".format(len(ordered)))
    return ordered, {q: dict(m) for q, m in ranks.items()}


def parse_log(path, url_map):
    """Read the log ONCE into per-session occurrence lists.

    Returns (sessions, stats) where sessions maps session id to a list of
    (query_canonical, set_of_clicked_experts) in log order, with only
    CONSECUTIVE repeats of a query merged.  Every query is kept, including
    ones outside the evaluation set, because the partition needs them.
    """
    raw = defaultdict(list)     # sid -> [(qcanon, expert or None)]
    event_counts = defaultdict(int)
    n_rows = n_click_rows = n_unmapped_expert = n_no_query = 0

    with open(path, "r", encoding="utf-8", newline="") as f:
        sample = f.read(2048)
        f.seek(0)
        delim = "\t" if "\t" in sample else ","
        for row in csv.reader(f, delimiter=delim):
            n_rows += 1
            # Search rows need only session/event/query.  Requiring the
            # profile-URL column here would silently remove shorter search
            # rows and weaken lexical boundary detection.
            if len(row) <= max(COL_SESSION, COL_EVENT, COL_QUERY):
                continue
            ev = row[COL_EVENT].strip()
            event_counts[ev] += 1
            q = canonicalize(row[COL_QUERY])
            if not q:
                n_no_query += 1
                continue
            is_click = (ev == CLICK_EVENT
                        and row[COL_ENTITY].strip() == CLICK_ENTITY)
            is_search = (USE_SEARCH_EVENTS and ev == SEARCH_EVENT)
            if not is_click and not is_search:
                continue
            sid = row[COL_SESSION].strip()
            if is_click:
                n_click_rows += 1
                if len(row) <= COL_PROFILE_URL:
                    n_unmapped_expert += 1
                    raw[sid].append((q, None))
                    continue
                eid = url_map.get(extract_profile_key(row[COL_PROFILE_URL]))
                if not eid:
                    n_unmapped_expert += 1
                    raw[sid].append((q, None))
                    continue
                raw[sid].append((q, eid))
            else:
                raw[sid].append((q, None))

    sessions = {}
    for sid, events in raw.items():
        occs = []
        for q, eid in events:
            if occs and occs[-1][0] == q:
                if eid:
                    occs[-1][1].add(eid)
            else:
                occs.append((q, {eid} if eid else set()))
        sessions[sid] = occs

    stats = {
        "rows": n_rows,
        "click_rows": n_click_rows,
        "unmapped_expert": n_unmapped_expert,
        "rows_without_query": n_no_query,
        "sessions": len(sessions),
        "event_counts": dict(event_counts),
    }
    return sessions, stats


# ── self-test, run before anything touches the collection ───────────────────

def self_test():
    out = []
    state = {"ok": True}

    def check(name, got, want):
        good = got == want
        state["ok"] = state["ok"] and good
        out.append("  [{}] {}".format("PASS" if good else "FAIL", name))
        if not good:
            out.append("        expected {}".format(
                sorted(want) if isinstance(want, (set, list)) else want))
            out.append("        got      {}".format(
                sorted(got) if isinstance(got, (set, list)) else got))

    out.append("SELF-TEST OF THE EXTRACTION RULE AND THE UNIT POLICIES")
    out.append("=" * 70)

    # ── the six-rank case that defines the rule ────────────────────────────
    p, cx = session_evidence(["A", "B", "C", "D", "E", "F"], {"B", "E"},
                             extended=True, use_norank=True)
    out.append("")
    out.append("1. SERP A B* C D E* F  (clicks at ranks 2 and 5)")
    check("exactly eight preferences",
          {(a, b) for a, b, _ in p},
          {("B", "A"), ("B", "C"), ("B", "D"), ("B", "F"),
           ("E", "A"), ("E", "C"), ("E", "D"), ("E", "F")})
    check("B > F is produced, not only E > F",
          ("B", "F", "next") in p, True)
    check("labels", {(a, b, c) for a, b, c in p},
          {("B", "A", "strong"), ("B", "C", "exam"), ("B", "D", "exam"),
           ("B", "F", "next"),
           ("E", "A", "strong"), ("E", "C", "strong"), ("E", "D", "strong"),
           ("E", "F", "next")})
    check("nothing between the two clicked experts",
          {(a, b) for a, b, _ in p} & {("B", "E"), ("E", "B")}, set())
    check("prefix is exactly A..F, so 15 co-examined pairs", len(cx), 15)

    # ── a click at rank 1, the case the extension exists for ───────────────
    p, cx = session_evidence(["A", "B", "C"], {"A"}, extended=True)
    out.append("")
    out.append("2. SERP A* B C  (click at rank 1)")
    check("the extension yields A > B, so the click is not wasted",
          {(a, b, c) for a, b, c in p}, {("A", "B", "next")})
    check("C is outside the examined set",
          {b for _, b, _ in p} & {"C"}, set())
    check("one co-examined pair, A and B", set(cx), {("A", "B")})
    check("under the strict prefix the same click yields nothing",
          session_evidence(["A", "B", "C"], {"A"}, extended=False)[0], set())

    # ── unmatched clicks ───────────────────────────────────────────────────
    out.append("")
    out.append("3. SERP A B C* D with an additional click on Z, unranked")
    p, cx = session_evidence(["A", "B", "C", "D"], {"C", "Z"},
                             extended=True, use_norank=True)
    check("the matched click still gives its three preferences",
          {(a, b, c) for a, b, c in p if a == "C"},
          {("C", "A", "strong"), ("C", "B", "strong"), ("C", "D", "next")})
    check("Z expresses directions without a rank",
          {(a, b, c) for a, b, c in p if a == "Z"},
          {("Z", "A", "norank"), ("Z", "B", "norank"),
           ("Z", "D", "norank")})
    check("nothing between Z and C, both clicked",
          {(a, b) for a, b, _ in p} & {("Z", "C"), ("C", "Z")}, set())
    check("Z is co-examined with the prefix", cx[("A", "Z")], "pref")
    check("Z and C recorded as co-examined, both clicked",
          cx[("C", "Z")], "both_clk")

    out.append("")
    out.append("4. policy 'drop' equivalent: no norank evidence")
    p_nr, _ = session_evidence(["A", "B", "C", "D"], {"C", "Z"},
                               extended=True, use_norank=False)
    check("only the matched click contributes",
          {a for a, _, _ in p_nr}, {"C"})

    out.append("")
    out.append("5. every click unmatched: no prefix, no evidence")
    check("nothing at all",
          session_evidence(["A", "B"], {"Z"}, extended=True,
                           use_norank=True), (set(), {}))

    # ── the cases neither rule fixes ───────────────────────────────────────
    out.append("")
    out.append("6. the extension rescues a partly-clicked prefix")
    p, _ = session_evidence(["A", "B", "C"], {"A", "B"}, extended=True)
    check("C is the one-beyond position, so both clicks are used",
          {(a, b, c) for a, b, c in p},
          {("A", "C", "next"), ("B", "C", "next")})

    out.append("")
    out.append("6b. residual gap: the extension position is clicked too")
    p, cx = session_evidence(["A", "B", "C"], {"A", "B", "C"}, extended=True)
    check("no preference is available", p, set())
    check("but the co-examination is still recorded",
          cx[("A", "B")], "both_clk")

    out.append("")
    out.append("7. residual gap: deepest click at the last captured rank")
    p, _ = session_evidence(["A", "B"], {"B"}, extended=True)
    check("only the strong pair, there is no rank 3 to extend to",
          {(a, b, c) for a, b, c in p}, {("B", "A", "strong")})

    # ── labels and duplication ─────────────────────────────────────────────
    p, cx = session_evidence(["A", "B", "C", "D"], {"A", "C"}, extended=True)
    out.append("")
    out.append("8. SERP A* B C* D  (clicks at ranks 1 and 3)")
    check("four preferences",
          {(a, b) for a, b, _ in p},
          {("A", "B"), ("A", "D"), ("C", "B"), ("C", "D")})
    check("C > B is strong (B above C)",
          {q for q in p if q[2] == "strong"}, {("C", "B", "strong")})
    check("A > B is exam (B below A, at or above the deepest click)",
          {q for q in p if q[2] == "exam"}, {("A", "B", "exam")})
    check("both clicked experts reach D, and only once each",
          sorted(q for q in p if q[2] == "next"),
          [("A", "D", "next"), ("C", "D", "next")])
    check("A vs C: co-examined, both clicked, no direction inferred",
          cx[("A", "C")], "both_clk")

    out.append("")
    out.append("9. repeat clicks on one expert in one unit")
    check("evidence is not multiplied",
          session_evidence(["A", "B", "C"], {"C"}, extended=True)[0],
          session_evidence(["A", "B", "C"], {"C", "C"}, extended=True)[0])

    p, _ = session_evidence(["A", "B", "C", "D", "E"], {"D"}, extended=True)
    out.append("")
    out.append("10. structural: with one frozen SERP, 'strong' can only name")
    out.append("    the DEEPER expert of a pair as preferred, exam and next")
    out.append("    only the shallower")
    check("holds for every strong pair",
          all("ABCDE".index(a) > "ABCDE".index(b)
              for a, b, c in p if c == "strong"), True)
    check("holds in reverse for exam and next",
          all("ABCDE".index(a) < "ABCDE".index(b)
              for a, b, c in p if c in ("exam", "next")), True)

    out.append("")
    out.append("11. co-examination without a direction must be recorded, or")
    out.append("    the support rate cannot be computed")
    _, cx = session_evidence(["A", "B", "C", "D"], {"C"}, extended=True)
    check("A vs B recorded as co-examined without a direction",
          cx[("A", "B")], "both_skp")

    out.append("")
    out.append("12. true displayed ranks survive an unmapped-profile gap")
    p, _ = session_evidence(["A", None, "C", "D"], {"C"},
                            extended=True)
    check("rank 4 remains the one-beyond result after a gap at rank 2",
          p, {("C", "A", "strong"), ("C", "D", "next")})

    out.append("")
    out.append("13. an unranked click never compares with a gap placeholder")
    p, _ = session_evidence(["A", None, "C", "D"], {"C", "Z"},
                            extended=True, use_norank=True)
    check("norank evidence contains only real expert identifiers",
          {x for pref in p for x in pref[:2] if x is None}, set())
    check("Z is compared with known skipped A and D, not missing rank 2",
          {q for q in p if q[0] == "Z"},
          {("Z", "A", "norank"), ("Z", "D", "norank")})

    # ══ the new axes ═══════════════════════════════════════════════════════

    out.append("")
    out.append("14. query text: tokens, aliases, acronyms")
    check("stopwords are dropped", norm_tokens("the theory of computation"),
          ["theory", "computation"])
    check("'ai' expands to the phrase", expand_tokens("ai")[0],
          {"artificial", "intelligence"})
    check("expansion is reported as fired", expand_tokens("ai")[1], True)
    check("an ordinary query fires no alias",
          expand_tokens("cancer genomics")[1], False)
    check("acronym rule catches ai / artificial intelligence",
          acronym_match("ai", "artificial intelligence"), True)
    check("and machine learning, without a table entry",
          acronym_match("machine learning", "ml"), True)
    check("a single letter is not treated as an acronym",
          acronym_match("a", "artificial"), False)
    check("unrelated queries do not match",
          acronym_match("cancer", "artificial intelligence"), False)
    out.append("")
    out.append("15. session continuity")
    check("'time' never splits, whatever the text",
          continues_session("cancer", "quantum computing", "time"),
          True)
    check("lexical: a shared word continues the session",
          continues_session("cancer genomics", "cancer imaging",
                            "lexical"), True)
    check("lexical: no shared word splits it",
          continues_session("cancer genomics", "quantum computing",
                            "lexical"), False)
    check("lexical: adding a word continues it",
          continues_session("machine learning",
                            "machine learning health", "lexical"),
          True)
    check("synonymy survives the split test",
          continues_session("ai", "artificial intelligence",
                            "lexical"), True)

    out.append("")
    out.append("16. units: baseline reduces to one context per query")
    t2i = {"artificial intelligence": "1", "cancer": "2",
           "machine learning": "3"}
    sess = {"s1": [("artificial intelligence", {"A"}),
                   ("cancer", {"B"})]}
    u_base, _ = build_units(sess, t2i,
                            {"session": "time", "aggregation": "per_query"})
    check("two units, one per query",
          sorted((k[1], v) for k, v in u_base.items()),
          [("1", {"A"}), ("2", {"B"})])

    out.append("")
    out.append("17. lexical splitting separates a re-issued query")
    sess = {"s1": [("machine learning", {"A"}),
                   ("cancer", {"B"}),
                   ("machine learning", {"C"})]}
    u_time, st_t = build_units(sess, t2i,
                               {"session": "time", "aggregation": "per_query"})
    check("under 'time' the re-issued query is ONE unit",
          sorted((k[1], v) for k, v in u_time.items()),
          [("2", {"B"}), ("3", {"A", "C"})])
    u_lex, st_l = build_units(sess, t2i,
                              {"session": "lexical", "aggregation": "per_query"})
    check("under 'lexical' it becomes TWO units",
          sorted((k[1], v) for k, v in u_lex.items()),
          [("2", {"B"}), ("3", {"A"}), ("3", {"C"})])
    check("the re-issue is counted", st_l["reissued_occurrences"], 1)
    check("and the session is recorded as split",
          st_l["sessions_split"], 1)

    out.append("")
    out.append("ALL PASS" if state["ok"]
               else "FAILURES PRESENT -- do not use the output")
    return state["ok"], "\n".join(out)


# ── per-capture, per-policy build ───────────────────────────────────────────

def build_capture(capture, serp_order, serp_rank, units, unit_stats, policy,
                  out_prefs, out_examples, id_to_text, self_test_report):
    tag = policy_tag(policy)
    print("\n" + "=" * 74)
    print("BUILDING {} / {}".format(capture.upper(), tag))

    dir_agg = defaultdict(lambda: {c: 0 for c in CATS})
    coex_agg = defaultdict(lambda: {"coexam": 0, "both_clk": 0,
                                    "both_skp": 0})
    n_units = n_used = n_no_serp = 0
    n_unmatched_units = n_dropped_unmatched = n_all_unmatched = 0
    n_ce_total = n_ce_no_rank = 0
    n_no_pref_all_clicked = n_no_pref_at_end = 0
    obs = {c: 0 for c in CATS}
    clicks_per_unit = defaultdict(int)

    clicked_pairs = set()      # every (query, expert) clicked, matched or not
    preferred_pairs = set()    # every (query, expert) winning a preference

    for (unit_key, qid), clicked in units.items():
        n_units += 1
        order = serp_order.get(qid)
        if not order:
            n_no_serp += 1
            continue
        in_serp = set(order)
        for e in clicked:
            if UNMATCHED_POLICY == "keep" or e in in_serp:
                clicked_pairs.add((qid, e))
        n_ce_total += len(clicked)
        missing = [e for e in clicked if e not in in_serp]
        n_ce_no_rank += len(missing)
        if missing:
            n_unmatched_units += 1
            if UNMATCHED_POLICY == "drop":
                n_dropped_unmatched += 1
                continue
            if len(missing) == len(clicked):
                n_all_unmatched += 1
                continue

        prefs, coexam = session_evidence(order, clicked)
        if not prefs and not coexam:
            continue
        n_used += 1
        clicks_per_unit[min(len(clicked), 5)] += 1
        if not prefs:
            pos = {x: i + 1 for i, x in enumerate(order)}
            ranked = [e for e in clicked if e in pos]
            if ranked and max(pos[e] for e in ranked) >= len(order):
                n_no_pref_at_end += 1
            else:
                n_no_pref_all_clicked += 1

        for a, b, cat in prefs:
            if a is None or b is None:
                raise AssertionError(
                    "Missing placeholder in preference: capture={}, "
                    "qid={}, unit={}".format(capture, qid, unit_key))
            dir_agg[(qid, a, b)][cat] += 1
            obs[cat] += 1
            if cat in PRIMARY_LABELS:
                preferred_pairs.add((qid, a))
        for (x, y), kind in coexam.items():
            coex_agg[(qid, x, y)]["coexam"] += 1
            if kind in ("both_clk", "both_skp"):
                coex_agg[(qid, x, y)][kind] += 1

    rows = {}
    for (qid, a, b), counts in dir_agg.items():
        key, fwd = ((qid, a, b), True) if a < b else ((qid, b, a), False)
        if key not in rows:
            rows[key] = {c: [0, 0] for c in CATS}
        for c in CATS:
            rows[key][c][0 if fwd else 1] += counts[c]
    for key in coex_agg:
        rows.setdefault(key, {c: [0, 0] for c in CATS})

    with open(out_prefs, "w", encoding="utf-8") as f:
        f.write("qid\ta\tb\trank_a\trank_b"
                "\tstrong_ab\texam_ab\tnext_ab\tnorank_ab"
                "\tstrong_ba\texam_ba\tnext_ba\tnorank_ba"
                "\tcoexam\tboth_clk\tboth_skp\n")
        for (qid, a, b) in sorted(
                rows, key=lambda k: (int(k[0]) if k[0].isdigit() else 0,
                                     k[1], k[2])):
            v = rows[(qid, a, b)]
            e = coex_agg.get((qid, a, b),
                             {"coexam": 0, "both_clk": 0, "both_skp": 0})
            rk = serp_rank.get(qid, {})
            rank_a = rk.get(a, "")
            rank_b = rk.get(b, "")
            f.write("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}"
                    "\t{}\t{}\t{}\n"
                    .format(qid, a, b, rank_a, rank_b,
                            v["strong"][0], v["exam"][0], v["next"][0],
                            v["norank"][0],
                            v["strong"][1], v["exam"][1], v["next"][1],
                            v["norank"][1],
                            e["coexam"], e["both_clk"], e["both_skp"]))

    # ── diagnostics on the primary set ─────────────────────────────────────
    prim = {}
    for k, v in rows.items():
        ab = sum(v[c][0] for c in PRIMARY_LABELS)
        ba = sum(v[c][1] for c in PRIMARY_LABELS)
        if ab + ba > 0:
            prim[k] = (ab, ba, v)

    n_prim = len(prim)
    n_both_dir = sum(1 for ab, ba, _ in prim.values() if ab > 0 and ba > 0)
    fired = [ab + ba for ab, ba, _ in prim.values()]
    coex = [coex_agg.get(k, {"coexam": 0})["coexam"] for k in prim]
    da, dsr = [], []
    for k, (ab, ba, _) in prim.items():
        da.append(max(ab, ba) / float(ab + ba))
        c = coex_agg.get(k, {"coexam": 0})["coexam"]
        if c:
            dsr.append(max(ab, ba) / float(c))

    deeper = shallower = n_rank_unknown = n_position_tie = 0
    per_query = defaultdict(int)
    for (qid, a, b), (ab, ba, v) in prim.items():
        per_query[qid] += 1
        pab = sum(v[c][0] for c in POSITIONED)
        pba = sum(v[c][1] for c in POSITIONED)
        if pab + pba == 0:
            n_rank_unknown += 1          # norank-only pair, no position
            continue
        if pab == pba:
            n_position_tie += 1
            continue
        winner, loser = (a, b) if pab > pba else (b, a)
        rw = serp_rank.get(qid, {}).get(winner)
        rl = serp_rank.get(qid, {}).get(loser)
        if rw is None or rl is None:
            n_rank_unknown += 1
        elif rw > rl:
            deeper += 1
        else:
            shallower += 1

    uncovered = clicked_pairs - preferred_pairs

    def dist(vals):
        if not vals:
            return "n/a"
        v = sorted(vals)

        def q(p):
            return v[min(int(p * len(v)), len(v) - 1)]
        return ("min {:.2f}  p25 {:.2f}  med {:.2f}  p75 {:.2f}  "
                "p95 {:.2f}  max {:.2f}".format(v[0], q(.25), q(.5),
                                                q(.75), q(.95), v[-1]))

    d = []
    A = d.append
    A("PREFERENCE SET: DIAGNOSTICS")
    A("=" * 74)
    A("  capture          : {}".format(capture))
    A("  policy tag       : {}".format(tag))
    A("  session policy   : {}".format(policy["session"]))
    A("  aggregation      : {}".format(policy["aggregation"]))
    A("")
    A("Rule: within the examined set (ranks 1..{}), a clicked expert is"
      .format("deepest click + 1" if EXTENDED_PREFIX else "deepest click"))
    A("preferred to an unclicked one.  Labels record position only; the")
    A("primary set is {}.".format(" + ".join(PRIMARY_LABELS)))
    A("")
    A("  EXTENDED_PREFIX  = {}".format(EXTENDED_PREFIX))
    A("  UNMATCHED_POLICY = '{}'".format(UNMATCHED_POLICY))
    if not EXTENDED_PREFIX:
        A("  SENSITIVITY RUN: strict cascade prefix; a click at rank 1")
        A("  produces no preference, so coverage will be lower.")
    if UNMATCHED_POLICY == "drop":
        A("  SENSITIVITY RUN: units with an unmatched click are discarded")
        A("  entirely.  This judges fewer pairs than the four click-to-grade")
        A("  schemes, so the five qrels files will NOT share a judged set.")
    A("")
    A("How the units were formed")
    A("-" * 74)
    A("  log sessions                            : {:,}".format(
        unit_stats.get("sessions", 0)))
    A("  query occurrences (consecutive merged)  : {:,}".format(
        unit_stats.get("occurrences", 0)))
    A("    re-issued after another query         : {:,}".format(
        unit_stats.get("reissued_occurrences", 0)))
    A("      Under per-query aggregation this is the only population a finer")
    A("      partition can act on.  If it is near zero, the partition axis")
    A("      cannot matter except through pooling, and that should be said")
    A("      rather than left for the reader to infer from equal outputs.")
    A("  sub-sessions produced                   : {:,}".format(
        unit_stats.get("subsessions", 0)))
    A("    sessions actually cut                 : {:,} ({:.1%})".format(
        unit_stats.get("sessions_split", 0),
        unit_stats.get("sessions_split", 0) /
        float(unit_stats.get("sessions", 0) or 1)))
    A("  units before restricting to eval queries: {:,}".format(
        unit_stats.get("units_total", 0)))
    A("  groups holding >1 query text            : {:,}".format(
        unit_stats.get("multi_query_classes", 0)))
    A("  synonymy: alias table fired             : {:,}".format(
        unit_stats.get("alias_fired", 0)))
    A("  synonymy: acronym rule fired            : {:,}".format(
        unit_stats.get("acronym_fired", 0)))
    A("      An alias table that fires a handful of times did not drive")
    A("      any result.  Report the count rather than implying a lexicon.")
    A("")
    A("Input")
    A("-" * 74)
    A("  (unit, query) units with clicks         : {:,}".format(n_units))
    A("    query has no captured SERP            : {:,}".format(n_no_serp))
    A("    contained an unmatched click          : {:,} ({:.1%})".format(
        n_unmatched_units, n_unmatched_units / float(n_units or 1)))
    if UNMATCHED_POLICY == "drop":
        A("      policy 'drop' -> discarded            : {:,}".format(
            n_dropped_unmatched))
    else:
        A("      policy 'keep' -> retained with norank : {:,}".format(
            n_unmatched_units - n_all_unmatched))
        A("      every click unmatched, no prefix      : {:,}".format(
            n_all_unmatched))
    A("    CONTRIBUTING                          : {:,}".format(n_used))
    A("  clicked (unit, expert) occurrences      : {:,}".format(n_ce_total))
    A("    without a recoverable SERP rank       : {:,} ({:.1%})".format(
        n_ce_no_rank, n_ce_no_rank / float(n_ce_total or 1)))
    A("      these are experts clicked for the query that do not appear in")
    A("      the captured top-50 SERP, because the SERPs were re-captured")
    A("      after the logging window.  This is a different population from")
    A("      the clicks with no URL -> expert mapping.")
    if n_dropped_unmatched:
        A("")
        A("  NOTE: {:,} units ({:.1%}) were discarded.  The analysed units"
          .format(n_dropped_unmatched,
                  n_dropped_unmatched / float(n_units or 1)))
        A("  are therefore not the whole clicked population, and units")
        A("  with deep or drifted clicks are the ones most likely to be")
        A("  missing.  State this as a limitation, not as a filter.")
    A("")
    A("  Clicks per contributing unit (5+ pooled):")
    for k in sorted(clicks_per_unit):
        n = clicks_per_unit[k]
        A("    {}{:<3} units {:>7,} ({:.1%})".format(
            k, "+" if k == 5 else " ", n, n / float(n_used or 1)))
    A("")
    A("Coverage: does every click yield a preference?")
    A("-" * 74)
    A("  clicked (query, expert) pairs           : {:,}".format(
        len(clicked_pairs)))
    A("  of these, never preferred anywhere      : {:,} ({:.2%})".format(
        len(uncovered), len(uncovered) / float(len(clicked_pairs) or 1)))
    A("  units producing no preference:")
    A("    whole examined set was clicked        : {:,}".format(
        n_no_pref_all_clicked))
    A("    deepest click at the last SERP rank   : {:,}".format(
        n_no_pref_at_end))
    A("      these are the residual gaps neither the extension nor the")
    A("      norank label can close.  An expert in 'never preferred' is")
    A("      judged by the four click-to-grade schemes but not here, so the")
    A("      five qrels files would not share a non-zero set.  Resolve in")
    A("      build_pref_qrels.py (MISSING_POLICY) and report the count.")
    A("")
    A("Observations (unit-level)")
    A("-" * 74)
    A("  strong  skipped expert above the click  : {:,}".format(obs["strong"]))
    A("  exam    skipped below, within cascade   : {:,}".format(obs["exam"]))
    A("  next    one beyond the deepest click    : {:,}".format(obs["next"]))
    A("  norank  clicked expert has no rank      : {:,}".format(obs["norank"]))
    prim_obs = sum(obs[c] for c in PRIMARY_LABELS)
    A("  PRIMARY total                           : {:,}".format(prim_obs))
    A("    resting on the one-beyond extension   : {:.1%}".format(
        obs["next"] / float(prim_obs or 1)))
    A("    resting on an unranked clicked expert : {:.1%}".format(
        obs["norank"] / float(prim_obs or 1)))
    A("      both are weaker assumptions than Click > Skip Above; these")
    A("      shares are how much of the evidence depends on them.")
    A("")
    A("Pairs under the primary rule")
    A("-" * 74)
    A("  unordered pairs with a direction        : {:,}".format(n_prim))
    A("    one direction only                    : {:,} ({:.1%})".format(
        n_prim - n_both_dir, (n_prim - n_both_dir) / float(n_prim or 1)))
    A("    both directions (genuine conflict)    : {:,} ({:.1%})".format(
        n_both_dir, n_both_dir / float(n_prim or 1)))
    A("  units firing a direction       : {}".format(dist(fired)))
    A("  units co-examining a pair      : {}".format(dist(coex)))
    A("")
    A("  Descriptive statistics only.  No threshold is applied to either:")
    A("    DA  directional agreement    : {}".format(dist(da)))
    A("    DSR majority-direction rate  : {}".format(dist(dsr)))
    A("")
    A("  Majority positioned direction against the captured order:")
    A("    deeper preferred (order violated)     : {:,} ({:.1%})".format(
        deeper, deeper / float(n_prim or 1)))
    A("    shallower preferred (order satisfied) : {:,} ({:.1%})".format(
        shallower, shallower / float(n_prim or 1)))
    A("    position unknown (norank only)        : {:,} ({:.1%})".format(
        n_rank_unknown, n_rank_unknown / float(n_prim or 1)))
    A("    tied positioned directions            : {:,} ({:.1%})".format(
        n_position_tie, n_position_tie / float(n_prim or 1)))
    if deeper + shallower:
        A("    -> a run reproducing the captured SERP scores about acc = "
          "{:.4f}".format(shallower / float(deeper + shallower)))
        A("       over the pairs whose positions are known.")
    A("")
    A("  queries with a primary pair             : {:,}".format(
        len(per_query)))
    if per_query:
        v = sorted(per_query.values())
        A("  pairs per query : min {}  med {}  max {}".format(
            v[0], v[len(v) // 2], v[-1]))
    A("")

    busiest = sorted(per_query, key=lambda q: -per_query[q])[:N_EXAMPLE_QUERIES]
    for qid in busiest:
        A("-" * 74)
        A("Query {} \"{}\": {:,} pairs".format(
            qid, id_to_text.get(qid, ""), per_query[qid]))
        qrows = [(k, v) for k, v in prim.items() if k[0] == qid]
        qrows.sort(key=lambda kv: -(kv[1][0] + kv[1][1]))
        A("  {:<12} {:<12} {:>5} {:>5} {:>6} {:>6} {:>5} {:>5}".format(
            "a", "b", "r_a", "r_b", "a>b", "b>a", "DA", "DSR"))
        for (q, a, b), (ab, ba, v) in qrows[:8]:
            c = coex_agg.get((q, a, b), {"coexam": 0})["coexam"]
            rk = serp_rank.get(q, {})
            A("  {:<12} {:<12} {:>5} {:>5} {:>6.0f} {:>6.0f} {:>5.2f} {:>5}"
              .format(a, b, rk.get(a, "-"), rk.get(b, "-"), ab, ba,
                      max(ab, ba) / float(ab + ba),
                      "{:.2f}".format(max(ab, ba) / float(c)) if c else "-"))
        A("")

    report2 = "\n".join(d) + "\n"
    with open(out_examples, "w", encoding="utf-8") as f:
        f.write(self_test_report + "\n\n" + report2)
    print(report2)
    print("preferences -> {}".format(out_prefs))
    print("diagnostics -> {}".format(out_examples))

    # Output invariants required by the strict policy.
    if any(qid == SOURCE_QID_TO_KEEP for qid, _, _ in rows):
        raise AssertionError("Final qid 399 appeared in preference output.")

    # Returned so the cross-policy report can compare without re-reading.
    summary = {
        "tag": tag,
        "pairs": {k: (ab, ba) for k, (ab, ba, _) in prim.items()},
        "n_units": n_units,
        "n_used": n_used,
        "obs": dict(obs),
        "clicked_pairs": len(clicked_pairs),
        "uncovered": len(uncovered),
        "queries": len(per_query),
    }
    return summary


# ── cross-policy comparison: does the partition matter? ─────────────────────

def compare_policies(capture, summaries, out_path):
    """Compare every policy against BASELINE_TAG, for one capture.

    The question is Alistair's: if someone builds an evaluation collection
    from a click log and a later capture, do they have to be frightened of
    how the sessions were parsed?  A policy that changes the pair set but
    not the directions is a different answer from one that flips
    directions.
    """
    base = None
    for s in summaries:
        if s["tag"] == BASELINE_TAG:
            base = s
    if base is None:
        return ("Baseline tag {!r} not present in POLICY_GRID; no "
                "cross-policy comparison produced.\n".format(BASELINE_TAG))

    d = []
    A = d.append
    A("CROSS-POLICY COMPARISON, CAPTURE {}".format(capture.upper()))
    A("=" * 74)
    A("  baseline: {}".format(BASELINE_TAG))
    A("")
    A("  {:<18}{:>10}{:>10}{:>10}{:>10}{:>10}".format(
        "policy", "pairs", "new", "lost", "shared", "dir.changed"))
    A("  " + "-" * 70)

    bp = base["pairs"]
    for s in summaries:
        pp = s["pairs"]
        new = set(pp) - set(bp)
        lost = set(bp) - set(pp)
        shared = set(bp) & set(pp)
        flipped = 0
        for k in shared:
            ab0, ba0 = bp[k]
            ab1, ba1 = pp[k]
            dir0 = 0 if ab0 == ba0 else (1 if ab0 > ba0 else -1)
            dir1 = 0 if ab1 == ba1 else (1 if ab1 > ba1 else -1)
            if dir0 != dir1:
                flipped += 1
        A("  {:<18}{:>10,}{:>10,}{:>10,}{:>10,}{:>10,}".format(
            s["tag"], len(pp), len(new), len(lost), len(shared), flipped))

    A("")
    A("  {:<18}{:>10}{:>10}{:>10}{:>12}".format(
        "policy", "units", "used", "queries", "uncovered"))
    A("  " + "-" * 62)
    for s in summaries:
        A("  {:<18}{:>10,}{:>10,}{:>10,}{:>12,}".format(
            s["tag"], s["n_units"], s["n_used"], s["queries"],
            s["uncovered"]))

    A("")
    A("  Reading this table")
    A("  " + "-" * 70)
    A("  'new' and 'lost' say the policies disagree about WHICH pairs are")
    A("  judged.  'dir.changed' includes reversals and changes to/from ties")
    A("  in the majority direction of a shared pair.")
    A("  These are different effects: the first")
    A("  changes coverage and the second changes shared evidence.  Even if")
    A("  no shared direction changes, new or lost pairs can still alter")
    A("  retrieval scores and system ordering, so every qrels variant must")
    A("  be evaluated with the same system runs.")
    A("")
    A("  A row identical to the baseline is not a bug.  Under per_query,")
    A("  a finer partition can only act on queries re-issued after an")
    A("  intervening query; if the log has few of those, the rows coincide")
    A("  and that is the finding.")
    A("")

    text = "\n".join(d) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("cross-policy -> {}".format(out_path))
    return text


def main():
    ok, report = self_test()
    print(report + "\n")
    if not ok:
        sys.exit("Self-test failed; the extraction rule is wrong.")
    if UNMATCHED_POLICY not in ("drop", "keep"):
        sys.exit("UNMATCHED_POLICY must be 'drop' or 'keep'")

    tags = [policy_tag(p) for p in POLICY_GRID]
    if len(set(tags)) != len(tags):
        sys.exit("POLICY_GRID produces duplicate tags: {}".format(tags))
    if BASELINE_TAG not in tags:
        sys.exit("BASELINE_TAG {!r} is not produced by POLICY_GRID {}"
                 .format(BASELINE_TAG, tags))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    text_to_id, id_to_text = load_queries(QUERIES_PATH)
    url_map = load_profile_url_map(PROFILES_JSON)

    # The log does not depend on the capture, so read it once.
    sessions, lstats = parse_log(LOG_PATH, url_map)
    print("")
    print("Log rows                  : {:,}".format(lstats["rows"]))
    print("Profile click rows        : {:,}".format(lstats["click_rows"]))
    print("  no URL -> expert mapping: {:,}".format(
        lstats["unmapped_expert"]))
    print("Rows with no query text   : {:,}".format(
        lstats["rows_without_query"]))
    print("Sessions with usable rows : {:,}".format(lstats["sessions"]))
    print("")
    print("Event types present in the log (set SEARCH_EVENT from this list,")
    print("then USE_SEARCH_EVENTS = True, so that zero-click queries can")
    print("break query continuity):")
    for ev, n in sorted(lstats["event_counts"].items(),
                        key=lambda kv: -kv[1])[:15]:
        mark = ""
        if ev == CLICK_EVENT:
            mark = "   <- CLICK_EVENT"
        elif ev == SEARCH_EVENT:
            mark = "   <- SEARCH_EVENT ({})".format(
                "in use" if USE_SEARCH_EVENTS else "NOT in use")
        print("  {:<28} {:>10,}{}".format(ev, n, mark))
    if not USE_SEARCH_EVENTS:
        print("")
        print("  USE_SEARCH_EVENTS is False: the partition is computed over")
        print("  CLICKED queries only.  A zero-click query between two")
        print("  clicked ones cannot break continuity, so the partition is")
        print("  coarser than it would otherwise be.  Report this.")

    # Units depend on the policy but not on the capture, so build once.
    units_by_tag, stats_by_tag = {}, {}
    for policy in POLICY_GRID:
        tag = policy_tag(policy)
        units_by_tag[tag], stats_by_tag[tag] = build_units(
            sessions, text_to_id, policy)
        print("units for {:<18}: {:,}".format(
            tag, len(units_by_tag[tag])))

    for capture, serp_path in SERP_CAPTURES.items():
        if not os.path.isfile(serp_path):
            sys.exit("Missing SERP file for {}: {}".format(capture, serp_path))
        serp_order, serp_rank = load_serp(serp_path)

        summaries = []
        for policy in POLICY_GRID:
            tag = policy_tag(policy)
            out_prefs = os.path.join(
                OUTPUT_DIR, "preferences_{}_{}.tsv".format(capture, tag))
            out_examples = os.path.join(
                OUTPUT_DIR,
                "preference_diagnostics_{}_{}.txt".format(capture, tag))
            summaries.append(build_capture(
                capture, serp_order, serp_rank,
                units_by_tag[tag], stats_by_tag[tag], policy,
                out_prefs, out_examples, id_to_text, report))

        compare_policies(
            capture, summaries,
            os.path.join(OUTPUT_DIR,
                         "policy_comparison_{}.txt".format(capture)))


if __name__ == "__main__":
    main()
