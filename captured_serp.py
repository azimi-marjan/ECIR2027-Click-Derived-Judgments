from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict, defaultdict
from urllib.robotparser import RobotFileParser

# ════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════

BASE = ("data")

QUERIES_PATH  = BASE + "/EF_System/530queries.tsv"
PROFILES_JSON = BASE + "/FaE_profiles/all-profiles.json"

# An earlier capture, used only for the sanity check at the end.  None to skip.
REFERENCE_SERP = ("data/EF_System/"
                  "FaE_output_530queries_Sep12_trec.txt")

STAMP     = time.strftime("%Y%m%d")
OUT_DIR   = BASE + "/EF_System/serp"
OUT_TREC  = OUT_DIR + "/FaE_output_530queries_{}_trec.txt".format(STAMP)
CACHE_DIR = OUT_DIR + "/cache_{}_approved".format(STAMP)
LOG_PATH  = OUT_DIR + "/capture_log_{}.txt".format(STAMP)

SITE_ROOT = "https://findanexpert.unimelb.edu.au"

# The live search endpoint.  {query} and {page_size} are filled by page_url.
SEARCH_URL = (SITE_ROOT
              + "/searchresults?q={query}"
              + "&category=profile"
              + "&pageSize={page_size}"
              + "&sorting=relevance")

# "html" -> extract profile ids with PROFILE_ID_RE
# "json" -> parse as JSON and read JSON_ID_PATH
RESPONSE_FORMAT = "html"
PROFILE_ID_RE = re.compile(r"/profile/(\d+)")
JSON_ID_PATH = ["results", "id"]

# 20 per page, so three pages cover ranks 1-60 and 50 are kept.  If the
# validation shows queries stalling below 50 with RAW at a multiple of the
# page size, raise MAX_PAGES: extra pages are only fetched when the depth
# has not been reached.
DEPTH = 50
RESULTS_PER_PAGE = 20
PAGE_PARAM = "&pageNumber={page}"
MAX_PAGES = 3

CONTACT_EMAIL = "SET-YOUR-EMAIL"
USER_AGENT = ("FaE-thesis-capture/1.0 (PhD research, University of "
              "Melbourne; contact: {})")

# A missing or unreadable robots.txt stops the run unless this is True.
ALLOW_WITHOUT_ROBOTS = False

DELAY = 2.0
TIMEOUT = 30
MAX_RETRIES = 3
BACKOFF = 5.0

TAG = "FaESystem"

# ════════════════════════════════════════════════════════════════════════════


def load_queries(path):
    """Ordered {qid: query text}.  qids are kept exactly as they appear, so
    the capture covers every row; folding 399 into 398 happens later, in the
    analysis, as it does for the earlier snapshots."""
    out = OrderedDict()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0].strip():
                out[p[0].strip()] = p[1].strip()
    return out


def load_profile_url_map(path):
    """profile-page id -> AUT id, the same mapping the other scripts use."""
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

    out = {}
    for p in profiles:
        c = decode(p.get("contents", {}))
        rid = p.get("id") or c.get("id")
        m = PROFILE_ID_RE.search(str(c.get("fae_profile_url", "")))
        if m and rid:
            try:
                out[m.group(1)] = "AUT{:07d}".format(int(float(str(rid))))
            except (ValueError, TypeError):
                out[m.group(1)] = "AUT{}".format(str(rid).zfill(7))
    return out


# ── fetching ────────────────────────────────────────────────────────────────

def check_robots(url):
    """Returns {'allowed', 'crawl_delay'}, or None if robots.txt is
    unreadable.  None is a stop condition for the caller."""
    rp = RobotFileParser()
    try:
        rp.set_url(urllib.parse.urljoin(SITE_ROOT, "/robots.txt"))
        rp.read()
    except Exception as exc:
        print("  could not read robots.txt: {}".format(exc))
        return None
    ua = USER_AGENT.format(CONTACT_EMAIL)
    return {"allowed": rp.can_fetch(ua, url),
            "crawl_delay": rp.crawl_delay(ua)}


def enforce_robots(url):
    info = check_robots(url)
    if info is None:
        if ALLOW_WITHOUT_ROBOTS:
            print("  robots.txt unreadable; continuing because "
                  "ALLOW_WITHOUT_ROBOTS is enabled.")
            return
        sys.exit("robots.txt could not be read, so permission to crawl "
                 "cannot be confirmed.\nConfirm manually, then set "
                 "ALLOW_WITHOUT_ROBOTS = True if it is permitted.")
    if not info["allowed"]:
        sys.exit("robots.txt disallows this path. Stopping.")
    if info["crawl_delay"] and info["crawl_delay"] > DELAY:
        sys.exit("robots.txt requires a crawl delay of {} seconds; raise "
                 "DELAY and re-run.".format(info["crawl_delay"]))
    print("  robots.txt: allowed{}".format(
        ", crawl-delay {}s".format(info["crawl_delay"])
        if info["crawl_delay"] else ""))


def fetch(url):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT.format(CONTACT_EMAIL),
            "Accept": "text/html,application/json;q=0.9"
        }
    )

    wait, last = BACKOFF, None

    for _ in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as response:
                charset = (
                    response.headers.get_content_charset()
                    or "utf-8"
                )
                text = response.read().decode(
                    charset,
                    errors="replace"
                )

                blocked_markers = (
                    "Incapsula incident ID",
                    "_Incapsula_Resource",
                    "Request unsuccessful"
                )

                if any(marker in text for marker in blocked_markers):
                    raise RuntimeError(
                        "Request blocked by Imperva Incapsula: {}".format(
                            url
                        )
                    )

                return text

        except urllib.error.HTTPError as exc:
            last = exc

            if exc.code in (400, 401, 403, 404):
                raise

            time.sleep(wait)
            wait *= 2

        except RuntimeError:
            raise

        except Exception as exc:
            last = exc
            time.sleep(wait)
            wait *= 2

    raise last


def page_url(query, page_no):
    """URL for a one-based results page.  quote_plus encodes spaces as '+',
    which is valid in a query string."""
    url = SEARCH_URL.format(query=urllib.parse.quote_plus(query),
                            page_size=RESULTS_PER_PAGE)
    if PAGE_PARAM:
        url += PAGE_PARAM.format(page=page_no,
                                 offset=(page_no - 1) * RESULTS_PER_PAGE)
    return url


def extract_ids(text):
    """Ordered, de-duplicated profile ids from one response."""
    if RESPONSE_FORMAT == "json":
        try:
            data = json.loads(text)
        except ValueError:
            return []
        node = data
        for key in JSON_ID_PATH[:-1]:
            node = node.get(key, []) if isinstance(node, dict) else node
        leaf = JSON_ID_PATH[-1]
        ids = [str(item.get(leaf)) for item in
               (node if isinstance(node, list) else [])
               if isinstance(item, dict) and item.get(leaf) is not None]
    else:
        ids = PROFILE_ID_RE.findall(text)

    seen, ordered = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            ordered.append(i)
    return ordered


def capture_query(qid, query, refetch):
    """Fetch pages until DEPTH ids collected, a page adds nothing new, or
    MAX_PAGES is reached.  Returns (ids, pages_fetched, per_page_counts).

    The stop condition deliberately does not test len(ids) against
    RESULTS_PER_PAGE: the regex can also match profile links that are not
    results, so that count is not reliable.
    """
    collected, per_page = [], []
    for page_no in range(1, MAX_PAGES + 1):
        cache_file = os.path.join(CACHE_DIR, "q{}_p{}.txt".format(qid, page_no))
        if os.path.exists(cache_file) and not refetch:
            with open(cache_file, "r", encoding="utf-8") as f:
                text = f.read()
        else:
            text = fetch(page_url(query, page_no))
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write(text)
            time.sleep(DELAY)

        ids = extract_ids(text)
        per_page.append(len(ids))
        new_ids = [pid for pid in ids if pid not in collected]
        collected.extend(new_ids)

        if len(collected) >= DEPTH or not new_ids:
            break
    return collected[:DEPTH], len(per_page), per_page


# ── modes ───────────────────────────────────────────────────────────────────

def discover(query):
    os.makedirs(CACHE_DIR, exist_ok=True)
    print("Fetching pages 1 to {} for one query, to check extraction and"
          .format(min(MAX_PAGES, 3)))
    print("pagination before the full run.")
    print()
    enforce_robots(page_url(query, 1))
    print()

    pages = []
    for page_no in range(1, min(MAX_PAGES, 3) + 1):
        url = page_url(query, page_no)
        print("  page {}: {}".format(page_no, url))
        try:
            text = fetch(url)
        except Exception as exc:
            print("    FETCH FAILED: {}".format(exc))
            print("    Check SEARCH_URL, or whether the site needs a login.")
            return
        path = os.path.join(CACHE_DIR, "discover_p{}.html".format(page_no))
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        ids = extract_ids(text)
        pages.append(ids)
        print("    {:,} characters, {} profile ids, saved to {}".format(
            len(text), len(ids), os.path.basename(path)))
        time.sleep(DELAY)
    print()

    if not pages or not pages[0]:
        print("  NO profile ids found on page 1.  Either PROFILE_ID_RE does")
        print("  not match this site's links, or the results are rendered by")
        print("  JavaScript.  Open the saved file: if it contains no result")
        print("  names at all, use the browser Network tab to find the JSON")
        print("  request behind the page and set RESPONSE_FORMAT = 'json'.")
        return

    print("  First ten ids on page 1, in order:")
    for i, pid in enumerate(pages[0][:10], 1):
        print("    {:>2}. {}  ->  {}/profile/{}".format(i, pid, SITE_ROOT, pid))
    print()
    print("  CHECK THESE AGAINST THE BROWSER. Open the same search and")
    print("  compare the first ten researchers, in order. The regex matches")
    print("  every profile link on the page, so a featured or navigation")
    print("  profile would appear here and cannot be told apart")
    print("  automatically. If they do not match exactly, stop.")
    print()
    print("  ids on page 1        : {}   (RESULTS_PER_PAGE = {})".format(
        len(pages[0]), RESULTS_PER_PAGE))
    if len(pages[0]) != RESULTS_PER_PAGE:
        print("    These differ. If the page really holds {} results, set"
              .format(len(pages[0])))
        print("    RESULTS_PER_PAGE to match; otherwise the extra ids are")
        print("    not results and the pattern needs narrowing.")

    if len(pages) > 1:
        print()
        print("  Pagination check:")
        for i in range(1, len(pages)):
            prev, cur = set(pages[i - 1]), set(pages[i])
            new = len(cur - prev)
            print("    page {} vs page {}: {} ids, {} new, {} repeated"
                  .format(i + 1, i, len(cur), new, len(cur & prev)))
            if cur and cur == prev:
                print("      IDENTICAL to the previous page. PAGE_PARAM is")
                print("      wrong, so every query would stop at {}."
                      .format(RESULTS_PER_PAGE))
        total = len({p for page in pages for p in page})
        print("    distinct ids across {} pages: {}  (need {})".format(
            len(pages), total, DEPTH))
        if total < DEPTH:
            print("      Short of depth {}. Either this query has fewer"
                  .format(DEPTH))
            print("      results, or pagination is not working. Try a broad")
            print("      query such as 'cancer' before concluding.")


def load_reference(path):
    """qid -> [(expert, displayed rank)], preserving the rank gaps."""
    ref = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 4:
                continue
            try:
                rank = int(p[3])
            except ValueError:
                continue
            ref[p[0]].append((p[2], rank))
    return ref


def compare_to_reference(rows_by_qid):
    if not REFERENCE_SERP or not os.path.exists(REFERENCE_SERP):
        return
    ref = load_reference(REFERENCE_SERP)

    def depths(table):
        return [max(r for _, r in v) for v in table.values() if v]

    rd, nd = depths(ref), depths(rows_by_qid)
    print()
    print("Against {}".format(os.path.basename(REFERENCE_SERP)))
    print("-" * 70)
    print("  {:<34}{:>10}{:>10}".format("", "reference", "this run"))
    print("  {:<34}{:>10,}{:>10,}".format(
        "queries with mapped results", len(ref), len(rows_by_qid)))
    print("  {:<34}{:>10,}{:>10,}".format(
        "reaching displayed rank {}".format(DEPTH),
        sum(1 for d in rd if d >= DEPTH), sum(1 for d in nd if d >= DEPTH)))
    print("  {:<34}{:>10.1f}{:>10.1f}".format(
        "mean maximum displayed rank",
        sum(rd) / max(len(rd), 1), sum(nd) / max(len(nd), 1)))

    shared = set(ref) & set(rows_by_qid)
    if shared:
        ov = []
        for q in shared:
            a = set(e for e, _ in ref[q])
            b = set(e for e, _ in rows_by_qid[q])
            if a or b:
                ov.append(len(a & b) / float(len(a | b)))
        print("  {:<34}{:>20.3f}".format(
            "mean Jaccard overlap", sum(ov) / len(ov)))
    print()
    print("  Depth is measured by maximum displayed rank, not by row count,")
    print("  because unmapped profiles leave gaps. On the September file the")
    print("  two differ for 120 queries: 343 reach rank 50, but only 249")
    print("  have 50 rows.")
    print()
    print("  A large fall in depth means a pagination or extraction failure.")
    print("  A moderate fall in overlap may be genuine drift; near-zero")
    print("  overlap on most queries is a capture problem. Use Jaccard only")
    print("  as this sanity check, and RBO for the drift analysis itself.")


def run(refetch):
    if "SET-YOUR-EMAIL" in CONTACT_EMAIL:
        sys.exit("Set CONTACT_EMAIL before running.")

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    queries = load_queries(QUERIES_PATH)
    url_map = load_profile_url_map(PROFILES_JSON)
    print("queries: {:,}   profile-id -> AUT mappings: {:,}".format(
        len(queries), len(url_map)))
    print("up to {} pages per query, {} per page, depth {}".format(
        MAX_PAGES, RESULTS_PER_PAGE, DEPTH))
    enforce_robots(page_url("test", 1))
    print()

    rows_by_qid = OrderedDict()
    log = []
    n_ok = n_empty = n_fail = n_unmapped = 0
    raw_depths, mapped_counts = [], []
    max_rank_seen = 0
    start = time.time()

    for n, (qid, query) in enumerate(queries.items(), 1):
        try:
            ids, pages, per_page = capture_query(qid, query, refetch)
        except Exception as exc:
            n_fail += 1
            log.append("{}\t{}\tFAILED\t{}".format(qid, query, exc))
            print("  [{:>3}/{}] qid {:<5} FAILED: {}".format(
                n, len(queries), qid, exc))
            continue

        mapped = [pid for pid in ids if pid in url_map]
        raw_depths.append(len(ids))
        mapped_counts.append(len(mapped))
        log.append("{}\t{}\tRAW={}\tMAPPED={}\tPAGES={}\tPER_PAGE={}".format(
            qid, query, len(ids), len(mapped), pages,
            ",".join(str(x) for x in per_page)))

        if ids:
            n_ok += 1
        else:
            n_empty += 1

        # DISPLAYED rank, preserved across unmapped profiles.
        out = []
        for rank, pid in enumerate(ids, start=1):
            aut = url_map.get(pid)
            if not aut:
                n_unmapped += 1
                log.append("{}\t{}\tUNMAPPED PROFILE {}\tRANK {}".format(
                    qid, query, pid, rank))
                continue
            out.append((aut, rank))
            max_rank_seen = max(max_rank_seen, rank)
        if out:
            rows_by_qid[qid] = out

        if n % 25 == 0 or n == len(queries):
            done = time.time() - start
            print("  [{:>3}/{}] {:.0f}s elapsed, about {:.0f}s remaining"
                  .format(n, len(queries), done,
                          done / n * (len(queries) - n)))

    with open(OUT_TREC, "w", encoding="utf-8") as f:
        for qid, out in rows_by_qid.items():
            for aut, rank in out:
                f.write("{} Q0 {} {} {:.6f} {}\n".format(
                    qid, aut, rank, 1.0 / rank, TAG))
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")

    # ── validation ─────────────────────────────────────────────────────────
    print()
    print("VALIDATION")
    print("-" * 70)
    print("  query rows loaded            : {:,}  (expected 530)".format(
        len(queries)))
    print("  queries with results         : {:,}".format(n_ok))
    print("  empty                        : {:,}".format(n_empty))
    print("  failed                       : {:,}".format(n_fail))
    print("  maximum rank preserved       : {}  (expected {})".format(
        max_rank_seen, DEPTH))
    print()
    print("  RAW is what the site displayed; MAPPED is how many of those")
    print("  have an AUT id. RAW=50 with MAPPED=47 is a complete capture")
    print("  with three unmappable profiles, not a failure.")
    print("  reached RAW depth {}          : {:,} of {:,}".format(
        DEPTH, sum(1 for d in raw_depths if d >= DEPTH), len(raw_depths)))
    print("  mean RAW depth               : {:.1f}".format(
        sum(raw_depths) / max(len(raw_depths), 1)))
    print("  mean MAPPED per query        : {:.1f}".format(
        sum(mapped_counts) / max(len(mapped_counts), 1)))
    print("  unmapped results dropped     : {:,}".format(n_unmapped))

    hist = defaultdict(int)
    for d in raw_depths:
        hist[d] += 1
    for boundary in (RESULTS_PER_PAGE, 2 * RESULTS_PER_PAGE):
        if hist.get(boundary, 0) > 20:
            print()
            print("  WARNING: {} queries stop at exactly {} results."
                  .format(hist[boundary], boundary))
            print("  That is a page boundary, so PAGE_PARAM is probably")
            print("  wrong and the capture is not reaching depth {}."
                  .format(DEPTH))
            break

    print()
    print("serp  -> {}".format(OUT_TREC))
    print("log   -> {}".format(LOG_PATH))
    print("cache -> {}".format(CACHE_DIR))

    compare_to_reference(rows_by_qid)


def main():
    ap = argparse.ArgumentParser(
        description="Capture the top-50 Find an Expert SERP for every query.")
    ap.add_argument("--discover", metavar="QUERY",
                    help="fetch pages 1-3 for one query and report what can "
                         "be extracted")
    ap.add_argument("--refetch", action="store_true",
                    help="ignore the cache and fetch every query again")
    args = ap.parse_args()

    if args.discover:
        discover(args.discover)
    else:
        run(args.refetch)


if __name__ == "__main__":
    main()