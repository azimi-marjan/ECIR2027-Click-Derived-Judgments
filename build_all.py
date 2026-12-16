import argparse
import os
from pathlib import Path
import subprocess
import sys
from collections import defaultdict
import build_click_qrels as click
import build_pref_qrel as pref
import build_preference_session_sensitivity as session
from Eval_all import QRELS

ROOT = Path('data/EF_System')
OUT = ROOT / 'qrels'
HERE = Path(__file__).resolve().parent

def drop_gains(counts, ranks):
    """Reconstruction of the IPS drop variant. Filter before normalisation."""
    kept = {e:n for e,n in counts.items() if e in ranks}
    return click.query_gains(kept, ranks, 'ips_weight_one')[0]

def write_drop(capture, counts, ranks):
    path = Path(QRELS['IPS-drop-'+capture])
    with path.open('w') as f:
        for q in sorted(counts,key=int):
            grades = drop_gains(counts[q],ranks.get(q,{}))
            for e in sorted(grades,key=lambda x:(-grades[x],x)):
                print(q,0,e,click.GAIN_FMT.format(grades[e]),file=f)

def preferences():
    for tag, key, keep in [('time','Preference',True),('time','Preference-norank',False),
                           ('timelex','Preference-timelex',True)]:
        pref.PRIMARY_LABELS = ('strong','exam','next') + (('norank',) if keep else ())
        for c in ('c1','c2','c3'):
            pref.IN_PREFS = str(ROOT / 'pref' / f'preferences_{c}_{tag}-perquery.tsv')
            pref.REFERENCE_QRELS = pref.CAPTURES[c]['reference']
            pref.OUT_QRELS = QRELS[key+'-'+c]
            pref.OUT_QRELS_LAPL = str(ROOT/'pref'/f'laplace_{key}_{c}.txt')
            pref.OUT_REPORT = str(ROOT/'pref'/f'report_{key}_{c}.txt')
            pref.build_one(c)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    for module in (click,session,pref):
        passed,report = module.self_test()
        if not passed: raise ValueError(report)
    if drop_gains({'a':2,'b':80},{'a':2})!={'a':1.0} or drop_gains({'a':1},{}):
        raise ValueError('IPS drop test failed')
    print('Self-tests passed.')
    if args.check_only: return
    if OUT.exists() and any(OUT.iterdir()): sys.exit('Use an empty qrels folder for rebuilding.')
    OUT.mkdir(parents=True,exist_ok=True)
    exact,canonical,_=click.load_queries(click.QUERIES_PATH)
    counts,_=click.parse_clicks(click.LOG_PATH,exact,canonical,click.load_profile_url_map(click.PROFILES_JSON))
    grouped=defaultdict(dict)
    for (q,e),n in counts.items(): grouped[q][e]=n
    for month,c in click.CAPTURE_IDS.items():
        subprocess.run([sys.executable,str(HERE/'build_click_qrels.py')],check=True,
                       env=dict(os.environ,FAE_CAPTURE=month))
        write_drop(c,grouped,click.load_serp_ranks(session.SERP_CAPTURES[c]))
    session.main()
    preferences()
    missing=[p for p in QRELS.values() if not Path(p).stat().st_size]
    if missing or len(set(QRELS.values()))!=20: raise ValueError(missing)
    print('All 20 evaluation inputs are present.')
if __name__=='__main__': main()
