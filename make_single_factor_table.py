import csv
import itertools
import math
import os
import sys

BASE = ("data/EF_System")
TSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE, "eval_out", "results_all.tsv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, "tables")

SYSTEMS = ["bm25-best", "colbert-best", "bgem3-best", "sbert-best",
           "specter-best"]
NAMES = ["BM25", "ColBERTv2", "BGE-M3", "SBERT", "SPECTER2"]

# qrels label in results_all.tsv -> (mechanism, capture, unranked, session)
CONFIG = {
    "binary": ("Binary", "-", "-", "-"),
    "log-continuous": ("LogCont", "-", "-", "-"),
    "IPS-w1-c1": ("IPS", "1", "wt. one", "-"),
    "IPS-w2-c2": ("IPS", "2", "wt. one", "-"),
    "IPS-w3-c3": ("IPS", "3", "wt. one", "-"),
    "IPS-deepest-plus-one-c1": ("IPS", "1", "deep.+1", "-"),
    "IPS-deepest-plus-one-c2": ("IPS", "2", "deep.+1", "-"),
    "IPS-deepest-plus-one-c3": ("IPS", "3", "deep.+1", "-"),
    "IPS-drop-c1": ("IPS", "1", "drop", "-"),
    "IPS-drop-c2": ("IPS", "2", "drop", "-"),
    "IPS-drop-c3": ("IPS", "3", "drop", "-"),
    "Preference-c1": ("Pref", "1", "keep", "time"),
    "Preference-c2": ("Pref", "2", "keep", "time"),
    "Preference-c3": ("Pref", "3", "keep", "time"),
    "Preference-timelex-c1": ("Pref", "1", "keep", "+lex"),
    "Preference-timelex-c2": ("Pref", "2", "keep", "+lex"),
    "Preference-timelex-c3": ("Pref", "3", "keep", "+lex"),
    "Preference-norank-c1": ("Pref", "1", "drop", "time"),
    "Preference-norank-c2": ("Pref", "2", "drop", "time"),
    "Preference-norank-c3": ("Pref", "3", "drop", "time"),
}
FACTORS = ["Construction", "Capture", "Unranked clicks", "Session rule"]
FACTOR_ORDER = {f: i for i, f in enumerate(FACTORS)}

# Table 2 of the paper, for a cross-check of the loaded means.
PUBLISHED_BM25 = {
    "binary": 0.3536, "log-continuous": 0.3066, "IPS-w1-c1": 0.1723,
    "IPS-deepest-plus-one-c3": 0.1439, "Preference-norank-c3": 0.2726,
}


def load(path):
    data = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            data[(row["run"], row["qrels"])] = row
    return data


def means(data, qrels, metric="ndcg@10"):
    return [float(data[(s, qrels)][metric]) for s in SYSTEMS]


def tau(x, y):
    c = d = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        s = (x[i] - x[j]) * (y[i] - y[j])
        c += s > 0
        d += s < 0
    return (c - d) / 10.0


def pearson(x, y):
    mx, my = sum(x) / 5.0, sum(y) / 5.0
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def label(cfg):
    mech, cap, unr, sess = cfg
    if mech == "Binary":
        return r"\Binary"
    if mech == "LogCont":
        return r"\LogCont"
    if mech == "IPS":
        return r"\GeoIPS{} " + {"wt. one": r"wt.\ one",
                                "deep.+1": r"deep.\ $+1$",
                                "drop": "drop"}[unr]
    if unr == "drop":
        return r"\Pref{} time, drop"
    return r"\Pref{} " + ("$+$lex" if sess == "+lex" else "time") + ", keep"


def describe(a, b, factor):
    ca, cb = CONFIG[a], CONFIG[b]
    if factor == "Construction":
        return r"\Binary{} vs.\ \LogCont"
    if factor == "Capture":
        return "{}, C{} vs.\\ C{}".format(label(ca), ca[1], cb[1])
    if factor == "Unranked clicks":
        if ca[0] == "IPS":
            ua = {"wt. one": r"wt.\ one", "deep.+1": r"deep.\ $+1$",
                  "drop": "drop"}
            return r"\GeoIPS{} " + "{} vs.\\ {}, C{}".format(
                ua[ca[2]], ua[cb[2]], ca[1])
        return r"\Pref{} time, keep vs.\ drop, C" + ca[1]
    return r"\Pref{} keep, time vs.\ $+$lex, C" + ca[1]


def contrasts(data):
    out = []
    for a, b in itertools.combinations(CONFIG, 2):
        diff = [k for k in range(4) if CONFIG[a][k] != CONFIG[b][k]]
        if len(diff) != 1:
            continue
        factor = FACTORS[diff[0]]
        x, y = means(data, a), means(data, b)
        out.append((factor, a, b, tau(x, y), pearson(x, y)))
    out.sort(key=lambda r: FACTOR_ORDER[r[0]])
    return out


def row(cells):
    lines = [cells[0] if cells[0] else "%"]
    for k, c in enumerate(cells[1:], 1):
        lines.append("    " * k + "& " + c)
    lines.append(r"\\")
    return "\n".join(lines)


def write_summary(rows, path):
    applies = {"Construction": r"\Binary{} vs.\ \LogCont",
               "Capture": r"\GeoIPS, \Pref",
               "Unranked clicks": r"\GeoIPS, \Pref",
               "Session rule": r"\Pref"}
    body = []
    for f in FACTORS:
        rs = [r for r in rows if r[0] == f]
        kept = sum(1 for r in rs if r[3] == 1.0)
        frac = "{}/{}".format(kept, len(rs))
        if len(frac) < 5:
            frac = r"\D" + frac
        body.append(row([f, applies[f], frac,
                         "{:.4f}".format(min(r[4] for r in rs))]))
    text = "\n".join([
        r"\renewcommand{\tabcolsep}{0.8em}",
        r"\begin{tabular}{l",
        r"    l",
        r"        c",
        r"            S[table-format=1.4, round-mode=none]}",
        r"\toprule",
        row(["Factor", "Applies to", "Order preserved", "{Weakest $r$}"]),
        r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}", ""])
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_full(rows, path):
    body, prev = [], None
    for f, a, b, t, r in rows:
        if prev is not None and f != prev:
            body[-1] = body[-1][:-2] + r"\\[1ex]"
        body.append(row([f if f != prev else "", describe(a, b, f),
                         "{:.1f}".format(t), "{:.4f}".format(r),
                         "same" if t == 1.0 else "differs"]))
        prev = f
    text = "\n".join([
        "% SUPERVISOR CHECK: all 34 single-factor contrasts behind",
        "% Table~\\ref{tbl-single-factor}; generated from results_all.tsv.",
        "% Not for submission: change \\iffalse to \\iftrue to show it.",
        r"\iffalse",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\renewcommand{\tabcolsep}{0.5em}",
        r"\begin{tabular}{l",
        r"    l",
        r"        S[table-format=1.1, round-mode=none]",
        r"            S[table-format=1.4, round-mode=none]",
        r"                c}",
        r"\toprule",
        row(["Factor", "Contrast", r"{$\tau$}", "{Pearson $r$}", "Order"]),
        r"\midrule"] + body + [
        r"\bottomrule",
        r"\end{tabular}",
        r"\mycaption{All $34$ single-factor contrasts: pairs of "
        r"configurations identical in every category but one. $\tau$ is "
        r"Kendall's $\tau$ over the five-system order; $r$ is Pearson's "
        r"correlation over the five per-system mean {\ndcgten} values; "
        r"both are descriptive.}",
        r"\label{tbl-single-factor-full}",
        r"\end{table}",
        r"\fi", ""])
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    data = load(TSV)
    ok = True
    for q, v in PUBLISHED_BM25.items():
        got = means(data, q)[0]
        if abs(got - v) > 5e-4:
            ok = False
            print("MISMATCH {}: BM25 {:.6f}, Table 2 {:.4f}".format(q, got, v))
    print("cross-check against Table 2:", "OK" if ok else "FAILED")

    rows = contrasts(data)
    print("\nsingle-factor contrasts: {}".format(len(rows)))
    for f in FACTORS:
        rs = [r for r in rows if r[0] == f]
        weakest = min(rs, key=lambda r: r[4])
        print("  {:<16} order kept {}/{}   weakest r {:.4f} ({:.6f})  {} vs {}"
              .format(f, sum(1 for r in rs if r[3] == 1.0), len(rs),
                      weakest[4], weakest[4], weakest[1], weakest[2]))
    print("  order-changing contrasts:")
    for f, a, b, t, r in rows:
        if t != 1.0:
            print("    {:<16} {} vs {}".format(f, a, b))

    print("\nsystem order by measure, Preference capture 1:")
    for m in ["ndcg@10", "ndcg@100", "rbp", "map", "mrr", "p@100", "r@100"]:
        try:
            v = means(data, "Preference-c1", m)
        except KeyError:
            print("  {:<9} not in the file".format(m))
            continue
        order = [NAMES[i] for i in sorted(range(5), key=lambda i: -v[i])]
        print("  {:<9} {}".format(m, " > ".join(order)))

    os.makedirs(OUT, exist_ok=True)
    write_summary(rows, os.path.join(OUT, "tbl-single-factor.tex"))
    write_full(rows, os.path.join(OUT, "tbl-single-factor-full.tex"))
    print("\nwrote {}/tbl-single-factor.tex".format(OUT))
    print("wrote {}/tbl-single-factor-full.tex".format(OUT))


if __name__ == "__main__":
    main()