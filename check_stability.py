from pathlib import Path
import sys
from itertools import combinations
from statistics import median
import numpy as np
from per_query_stability import SYSTEMS, SPECS, SUPP_PAIRS, PER_QUERY_DIR, load_all_per_query
from configuration_comparison_updated import kendall_tau_b

def main(directory):
    data, _ = load_all_per_query(directory)
    ids = sorted(next(iter(data.values())))
    if len(ids) != 529 or any(sorted(d) != ids for d in data.values()):
        raise ValueError("Expected identical sets of 529 query IDs")
    scores = {k: np.array([v[q] for q in ids]) for k,v in data.items()}
    if any(not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Non-finite scores")
    means = [[scores[label, s].mean() for s in SYSTEMS] for label,_ in SPECS]
    pairs = list(combinations(means,2))
    ts = [kendall_tau_b(a,b) for a,b in pairs]
    rs = sorted(np.corrcoef(a,b)[0,1] for a,b in pairs)
    print(len(pairs), "configuration pairs;", sum(t==1 for t in ts), "identical orders")
    print("Kendall tau-b min, median:",min(ts),median(ts))
    print("Pearson min, median, upper middle:",rs[0],median(rs),rs[len(rs)//2])
    for s in SYSTEMS:
        corrs = []
        for a,b,_ in SUPP_PAIRS:
            x,y = scores[a,s],scores[b,s]
            keep = (x!=0)|(y!=0)
            corrs.append(np.corrcoef(x[keep],y[keep])[0,1])
        print(s, "min, median:",round(min(corrs),3), round(median(corrs),3))

if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else PER_QUERY_DIR)
