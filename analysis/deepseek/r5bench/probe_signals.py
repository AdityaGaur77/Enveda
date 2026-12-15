import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B

bench = B.load_bench()
sc, gl, ftA = B.load_signals()
formula, key = B.chem()

def rank_of_truth(fused, truth):
    order = sorted(fused, key=lambda s: (-fused[s], s))
    for i, s in enumerate(order):
        if s == truth:
            return i + 1
    return None

stats = {k: [] for k in ('sc', 'gl', 'pop', 'fused')}
for m in bench[:200]:
    mid = m['mid']
    cands = m['cands']
    smis = list(dict.fromkeys(c['smiles'] for c in cands))
    k14 = {s: key(s) for s in smis}
    sc_mid = sc.get(mid) or {}
    gl_d = gl.get(mid) or {}
    popd = {c['smiles']: c.get('pop') for c in cands}
    zs = B._z([None if sc_mid.get(k14[s]) is None else sc_mid[k14[s]][0] for s in smis])
    zg = B._z([gl_d.get(s) for s in smis])
    zp = B._z([popd.get(s) for s in smis])
    for name, zz in (('sc', zs), ('gl', zg), ('pop', zp)):
        fused = dict(zip(smis, zz))
        r = rank_of_truth(fused, m['truth_smiles'])
        stats[name].append(r if r else 99)
    fused = {s: float(a)+float(b)+float(c) for s, a, b, c in zip(smis, zs, zg, zp)}
    stats['fused'].append(rank_of_truth(fused, m['truth_smiles']) or 99)

import statistics
for k, v in stats.items():
    v = np.array(v)
    print(f'{k:6s} median rank {np.median(v):6.1f} | rank<=25 share {(v<=25).mean():.3f} | MRR {np.mean(np.where(v<=25, 1/v, 0)):.4f}')
# sign check on sc index 0 vs truth
hits = 0; tot = 0
for m in bench[:200]:
    mid = m['mid']
    sc_mid = sc.get(mid) or {}
    tv = sc_mid.get(m['key'])
    if tv is None:
        continue
    vals = [v[0] for v in sc_mid.values()]
    hits += tv[0] >= max(vals)
    tot += 1
print('sc index0 truth is max:', hits, '/', tot)
# check vector semantics: maybe index 0 is something else; print a few
m0 = bench[0]
sc0 = sc[m0['mid']]
print('sc entry sample:', m0['key'], sc0[m0['key']])
