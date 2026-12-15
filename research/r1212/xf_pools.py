"""Cross-formula bench, step 1: OTHER-formula candidates in the same +-10 ppm neutral-mass window as the r5 clean queries.
Same sources as r5_build_pools.py (PubChem tier, COCONUT; the v2 pool is formula-keyed, so its rows are added by formula mass).
Keeps every formula != the truth formula, records per-formula counts, samples up to DEPTH rows uniformly (md5 seed).
Out: analysis/deepseek/work/xf_cands.parquet (qk, skey, smiles, src, pop, formula), xf_stats.json, xf_queries.parquet"""
import sys, json, hashlib, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, 'analysis/deepseek')
import r5_build_pools as B   # reuse its _init/_window (same files, same ppm)

DEPTH = 300
W = B.WORK

def formula_mass(f, _c={}):
    if f not in _c:
        from rdkit.Chem import rdMolDescriptors as md
        from rdkit import Chem
        # exact mass from a formula string via a throwaway parse of element counts
        import re
        mono = dict(C=12.0, H=1.0078250319, N=14.0030740052, O=15.9949146221, S=31.97207069, P=30.97376151, F=18.99840320,
                    Cl=34.96885271, Br=78.9183376, I=126.904468, Si=27.9769265327, B=11.0093055, Se=79.9165218, Na=22.98976966, K=38.9637069)
        m = 0.; ok = True
        for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
            if el not in mono: ok = False; break
            m += mono[el] * (int(n) if n else 1)
        _c[f] = m if ok and not re.search(r'[+-]', f) else np.nan
    return _c[f]

def job(task):
    qk, qformula, qmass = task
    Chem, md = B._W['Chem'], B._W['md']
    t0 = time.time(); cand = {}; fcount = {}
    lo, hi, smis = B._window(float(qmass))
    ik = B._W['ik']; pop = np.asarray(B._W['ls'][lo:hi], np.float64) + np.asarray(B._W['lp'][lo:hi], np.float64)
    n_same = 0
    for i, s in enumerate(smis):
        k = ik[lo + i].decode('ascii', 'ignore')
        if k in cand: continue
        mol = Chem.MolFromSmiles(s)
        if mol is None: continue
        f = md.CalcMolFormula(mol)
        if f == qformula: n_same += 1; continue
        if '+' in f or '-' in f: continue          # charged species are not neutral candidates
        cand[k] = [s, 'pubchem', float(pop[i]), f]
    tol = float(qmass) * B.PPM * 1e-6
    cm = B._W['coco_mass']; ci = np.flatnonzero((cm >= qmass - tol) & (cm <= qmass + tol))
    for i in ci[:4000]:
        k = str(B._W['coco_keys'][i])
        if k in cand: continue
        mol = Chem.MolFromSmiles(str(B._W['coco_smiles'][i]))
        if mol is None: continue
        f = md.CalcMolFormula(mol)
        if f == qformula or '+' in f or '-' in f: continue
        cand[k] = [str(B._W['coco_smiles'][i]), 'coconut', 0.0, f]
    for f, g in B._W['pool_by_f'].items():
        fm = formula_mass(f)
        if f == qformula or not np.isfinite(fm) or abs(fm - qmass) > tol: continue
        for k, s in zip(g.key.astype(str), g.smiles.astype(str)):
            if k not in cand: cand[k] = [s, 'pool', 0.0, f]
    for v in cand.values(): fcount[v[3]] = fcount.get(v[3], 0) + 1
    items = sorted(cand.items())
    seed = int.from_bytes(hashlib.md5(('xf' + qk).encode()).digest()[:4], 'little')
    if len(items) > DEPTH:
        idx = np.random.default_rng(seed).choice(len(items), DEPTH, replace=False); items = [items[i] for i in sorted(idx)]
    return dict(qk=qk, n_other=len(cand), n_pc_same=n_same, n_formulas=len(fcount), fcount=fcount,
                rows=[(qk, k, v[0], v[1], v[2], v[3]) for k, v in items], secs=round(time.time() - t0, 1))

if __name__ == '__main__':
    q = pd.read_parquet(W / 'r5_queries2.parquet')
    clean = set(pd.read_parquet(W / 'r5_clean150.parquet').key)
    q = q[q.key.isin(clean)].reset_index(drop=True)
    q.to_parquet(W / 'xf_queries.parquet')
    tasks = [(str(r.key), str(r.formula), float(r.exact_mass)) for r in q.itertuples()]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6, initializer=B._init) as P:
        res = P.map(job, tasks, chunksize=2)
    rows = [x for r in res for x in r['rows']]
    pd.DataFrame(rows, columns=['qk', 'skey', 'smiles', 'src', 'pop', 'formula']).to_parquet(W / 'xf_cands.parquet')
    json.dump({r['qk']: {k: r[k] for k in ('n_other', 'n_pc_same', 'n_formulas', 'fcount', 'secs')} for r in res},
              open(W / 'xf_stats.json', 'w'))
    no = [r['n_other'] for r in res]
    print('queries', len(res), 'other-formula rows median', np.median(no), 'p90', np.percentile(no, 90), 'zero', sum(x == 0 for x in no))
    print('formulas per window median', np.median([r['n_formulas'] for r in res]), 'sampled rows', len(rows))
