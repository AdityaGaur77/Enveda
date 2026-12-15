"""Forward test against the specialty stores: do they hold these molecules under a *variant* form?

`big_presence_stage4.py` matched raw truth key against raw store key. The store key columns are raw
(verified on extlib2/extlibA: stored == raw InChIKey-14 for 1500/1500 rows), so that comparison was
convention-consistent. What it cannot see is a store holding the same molecule as a different tautomer,
whose raw key differs. This script adds that direction for the 894 truths:

  RAW  truth raw key  in store keys          (the number big_presence.md reports)
  FWD  canon(truth)   in store keys          (store holds a variant form of the truth)

  py -3.14 -X utf8 analysis/deepseek/big_identity_storefwd.py -> work/big_identity_storefwd.json
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import big_identity_canon as B
import big_presence_stage4 as S4

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')


def main():
    t0 = time.time()
    C = json.load(open(os.path.join(OUT, 'big_identity_canon.json')))
    T = pd.DataFrame(C['rows'])
    raw = set(T.ik_raw)
    can = set(T.ik_can)
    stores = S4.load_stores()
    print('stores loaded', len(stores), f'{time.time()-t0:.0f}s', flush=True)
    out = {}
    for tag, s in sorted(stores.items()):
        keys = set(np.asarray(s['keys'], dtype=str).tolist())
        r = len(raw & keys)
        f = len(can & keys)
        out[tag] = dict(n_keys=len(keys), raw=r, fwd=f, adds=f - r)
        print(f'{tag:13s} keys={len(keys):9d} RAW={r:4d} FWD={f:4d} adds={f-r:4d}', flush=True)
    out['n'] = len(T)
    json.dump(out, open(os.path.join(OUT, 'big_identity_storefwd.json'), 'w'), indent=2)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
