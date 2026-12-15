"""Class-3 generator reach with engine 1's OWN analog search (2026-10-27): casmi Engine.analogs (mass-shifted hybrid
similarity over the competition training spectra, +-200 Da, merged query) with every spectrum of the truth's structure
excluded (leave-structure-out = the class-3 situation). Parents = analogs with sim >= 0.3, top N (pipeline: 6; 20 in the
public 0.464 notebook's GEN_N_ANALOG idea). derive() with old rules (+ chain CH2) vs gen_reach2 rules; per-parent cap
60 (pipeline) and 300; tautomer-aware match. Analogs are cached in work/class3/engine_analogs.json.

python analysis/class3/gen_reach_engine.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from rdkit import Chem

sys.path.insert(0, os.path.dirname(__file__))
import gen_reach2 as R  # noqa: E402
from casmi.engine import Engine, EngineCfg  # noqa: E402  (path set by gen_reach)
from casmi.library import Library  # noqa: E402

ROOT = R.G.ROOT
CACHE = f'{ROOT}/work/class3/engine_analogs.json'
BASE = dict(R.G.D._TRANSFORMS)


def analogs_all(miss, bench):
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    L = Library(f'{ROOT}/work/cache')
    eng = Engine(L, None, None, EngineCfg())
    skey = np.asarray(L.struct_key)[L.sid]
    out, t0 = {}, time.time()
    for r in miss.itertuples():
        mol = bench[r.mid]
        sp = [dict(mz=np.asarray(s['mz'], float), it=np.asarray(s['it'], float),
                   mode=1 if s['mode'] == 'positive' else -1) for s in mol['spectra']]
        an = eng.analogs(sp, float(mol['mass']), exclude=skey == mol['key'])
        out[r.mid] = [(int(s), float(v), str(L.struct_smiles[s]), float(L.struct_mass[s])) for s, v, _, _ in an[:40]]
        print(f'[{time.time() - t0:5.0f}s] {r.mid} top sim {an[0][1] if an else 0:.3f}', flush=True)
    json.dump(out, open(CACHE, 'w'))
    return out


def reach(an, mass, tk, n_par, cap):
    parents = [a for a in an if a[1] >= 0.3][:n_par]
    n = 0
    for sid, sim, smi, pm in parents:
        prods = R.G.D.derive(smi, mass - pm, tol=0.004, max_steps=2, max_per_analog=cap)
        n += len(prods)
        if tk in {R.tkey(Chem.MolFromSmiles(p)) for p in prods + [smi]}:
            return True, n
    return False, n


def main():
    miss = pd.read_csv(f'{ROOT}/work/class3/reach2.csv')
    bench = {m['mid']: m for m in json.load(open(f'{ROOT}/work/isobench/bench.json'))}
    an = analogs_all(miss, bench)
    oracle_in = []
    for r in miss.itertuples():
        pk = R.G.ik14(Chem.MolFromSmiles(r.parent))
        oracle_in.append(any(R.G.ik14(Chem.MolFromSmiles(a[2])) == pk for a in an[r.mid][:20]))
    miss['oracle_in_top20'] = oracle_in
    res = {}
    for rules in ('old', 'new'):
        R.G.D._TRANSFORMS.clear(); R.G.D._TRANSFORMS.update(BASE); R.G.D._TRANSFORMS.update(R.G.EXTRA)
        if rules == 'new':
            R.G.D._TRANSFORMS.update(R.NEW)
        R.G.D._COMBOS = None; R.G.D._RXN.clear()
        for n_par, cap in ((6, 60), (20, 60), (20, 300)):
            hn = [reach(an[r.mid], bench[r.mid]['mass'], r.tk, n_par, cap) for r in miss.itertuples()]
            col = f'{rules}_p{n_par}_c{cap}'
            miss[col] = [h for h, _ in hn]; miss['n_' + col] = [n for _, n in hn]
            res[col] = (miss[col].mean(), int(miss[col].sum()), miss['n_' + col].median(), miss['n_' + col].quantile(.9))
    print('class-3 truths', len(miss), '| oracle parent among the top-20 engine analogs:', int(miss.oracle_in_top20.sum()))
    for k, (m, s, nm, n9) in res.items():
        print(f'{k:16s} reach {m:4.0%} ({s:2d})   products/molecule median {nm:.0f} p90 {n9:.0f}')
    miss.to_csv(f'{ROOT}/work/class3/reach_engine.csv', index=False)


if __name__ == '__main__':
    main()
