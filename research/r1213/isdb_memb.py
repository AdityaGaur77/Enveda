"""Membership control for VOTEU (r1213): is the VOTEU gain spectrum or just 'in ISDB/LOTUS'?
MEMB  : leader uncovered -> highest-ranked covered member of ranks 2..5 to rank 1 (no cosine).
VOTEU : same lists, challenger = ISDB-best of ranks 2..5 with cos >= C (C .3, D .1 vs 0).
Also: VOTEU fires split by truth covered / not, and the same rule with C on lists where the challenger is the ONLY covered one."""
import pickle, json, numpy as np
L = pickle.load(open('research/r1213/isdb_bench_rows.pkl', 'rb'))
def rr(o, t):
    r = int(np.flatnonzero(o == t)[0]) + 1; return 1 / r if r <= 25 else 0.0
out = {}
for name, C in (('MEMB', None), ('VOTEU_C0.3', 0.3), ('VOTEU_C0.5', 0.5)):
    g = []; only = []; tc = []
    for d in L:
        o = d['o']; c = d['cos'][o][:5]
        if np.isfinite(c[0]) or not np.isfinite(c[1:]).any(): continue
        cov = 1 + np.flatnonzero(np.isfinite(c[1:]))
        j = cov[0] if C is None else 1 + int(np.nanargmax(c[1:]))
        if C is not None and c[j] < C: continue
        new = np.r_[o[j], np.delete(o, j)]; g.append(rr(new, d['t']) - rr(o, d['t'])); only.append(len(cov) == 1)
        tc.append(bool(np.isfinite(d['cos'][d['t']])))
    g = np.array(g); only = np.array(only); tc = np.array(tc)
    out[name] = dict(fires=len(g), gain=round(float(g.sum()), 2), fix=int((g > 0).sum()), hurt=int((g < 0).sum()),
                     gain_single_covered=round(float(g[only].sum()), 2), n_single=int(only.sum()),
                     gain_multi_covered=round(float(g[~only].sum()), 2), n_multi=int((~only).sum()), truth_covered_share=round(float(tc.mean()), 2))
print(json.dumps(out, indent=1)); json.dump(out, open('research/r1213/isdb_memb.json', 'w'), indent=1)
