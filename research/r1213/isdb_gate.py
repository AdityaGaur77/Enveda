"""VOTEU with a neural near-tie gate (r1213): fire only if the challenger's base score >= leader's - DZ (z-sum units).
Also the cap: keep the CAP fires with the largest cosine margin. Membership twin (MEMB + same gate) for contrast."""
import sys, pickle, json, hashlib, numpy as np
sys.path.insert(0, 'research/r1213')
L = pickle.load(open('research/r1213/isdb_bench_rows.pkl', 'rb'))
import pandas as pd
W = 'analysis/deepseek/work/'; WT = dict(v10=.48, v9=.22, cp=.16, v11=.14)
R = {x['qk']: x for x in pickle.load(open(W + 'web1208_np_scores.pkl', 'rb'))['rows']}
def z(v):
    v = np.asarray(v, float); m = np.isfinite(v)
    if m.sum() < 2 or np.std(v[m]) == 0: return np.zeros(len(v))
    return np.where(m, (v - v[m].mean()) / v[m].std(), 0.0)
for d in L:
    x = R[d['qk']]; ks = [m for m in WT if np.isfinite(np.asarray(x[m], float)).any()]
    d['base'] = sum(WT[m] * z(x[m]) for m in ks) / sum(WT[m] for m in ks)
def rr(o, t):
    r = int(np.flatnonzero(o == t)[0]) + 1; return 1 / r if r <= 25 else 0.0
out = {}
for DZ in (9, 1.0, 0.5, 0.25):
    for name, C in (('VOTEU', 0.3), ('MEMB', None)):
        g = []; hs = []
        for d in L:
            o = d['o']; c = d['cos'][o][:5]
            if np.isfinite(c[0]) or not np.isfinite(c[1:]).any(): continue
            cov = 1 + np.flatnonzero(np.isfinite(c[1:])); j = cov[0] if C is None else 1 + int(np.nanargmax(c[1:]))
            if C is not None and c[j] < C: continue
            if d['base'][o[j]] < d['base'][o[0]] - DZ: continue
            new = np.r_[o[j], np.delete(o, j)]; g.append(rr(new, d['t']) - rr(o, d['t'])); hs.append(d['h'])
        g = np.array(g); hs = np.array(hs)
        out[f'{name} DZ{DZ}'] = dict(fires=len(g), fix=int((g > 0).sum()), hurt=int((g < 0).sum()), gain=round(float(g.sum()), 2),
                                     per_fire=round(float(g.mean()), 3) if len(g) else 0, half0=round(float(g[hs == 0].sum()), 2), half1=round(float(g[hs == 1].sum()), 2))
for k, v in out.items(): print(k, v)
json.dump(out, open('research/r1213/isdb_gate.json', 'w'), indent=1)
