"""FMAJ rule on the cross-formula bench: if the full-window leader's formula != the window's most populated formula (counts from
the pools) and the best sampled row of that formula scores within DELTA of the leader, it becomes rank 1. Truth-labelled lists only
(truth in the same-formula sample). Gain = rank-1 hits after - before (truth's estimated full-window rank 1 or not).
Controls: jitter (same fire count, random lists, challenger = best row of a RANDOM other formula), md5 halves. LAM .25."""
import pickle, json, hashlib, numpy as np, pandas as pd
exec(open('research/r1212/a_xf.py').read().split('out = {}')[0])
rng = np.random.default_rng(0); L = []
for qk in sorted(set(same) & set(oth)):
    a, b = same[qk], oth[qk]
    if not len(b['keys']) or qk not in a['keys']: continue
    Ns, Nn = int(st5.loc[qk, 'full']), int(xst[qk]['n_other']); fc = dict(xst[qk]['fcount']); tf = '__truth__'; fc[tf] = Ns
    keys = a['keys'] + b['keys']; form = [tf] * len(a['keys']) + [FOR.get((qk, k), '?') for k in b['keys']]
    ks = [k for k in NN if np.isfinite(np.asarray(a[k] + b[k], float)).any()]
    sc = sum(WT[k] * z(a[k] + b[k]) for k in ks) / sum(WT[k] for k in ks)
    pv = np.array([POP.get((qk, k), np.nan) for k in keys], float); pv = np.where(np.isfinite(pv), pv, np.nanmin(pv)); sc = sc + 0.25 * z(pv)
    w = np.array([Ns / len(a['keys'])] * len(a['keys']) + [Nn / len(b['keys'])] * len(b['keys']))
    o = np.argsort(-sc, kind='stable'); cw = np.cumsum(w[o]); lead = o[np.searchsorted(cw, 1.0)] if cw[-1] >= 1 else o[0]
    t = a['keys'].index(qk); r1 = (1 + w[sc > sc[t]].sum()) < 1.5
    best = {}
    for i in o:
        best.setdefault(form[i], i)
    L.append(dict(qk=qk, h=int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2, sc=sc, form=form, lead=lead, t=t, r1=r1, best=best,
                  maj=max(fc, key=fc.get)))
def fire(d, delta):
    lf = d['form'][d['lead']]
    if lf == d['maj'] or d['maj'] not in d['best']: return None
    j = d['best'][d['maj']]
    return j if d['sc'][j] >= d['sc'][d['lead']] - delta else None
def gain(d, j): return int(j == d['t']) - int(d['r1'])
out = {'lists': len(L), 'r1_base': int(sum(d['r1'] for d in L)), 'leader_formula_is_majority': int(sum(d['form'][d['lead']] == d['maj'] for d in L)),
       'truth_formula_is_majority': int(sum(d['maj'] == '__truth__' for d in L))}
for delta in (0.25, 0.5, 1.0, 9):
    F = [(d, fire(d, delta)) for d in L]; F = [(d, j) for d, j in F if j is not None]
    g = [gain(d, j) for d, j in F]
    jit = []
    for _ in range(2000):
        s = 0
        for i in rng.choice(len(L), len(F), replace=False):
            d = L[i]; fs = [f for f in d['best'] if f != d['form'][d['lead']]]
            if fs: s += gain(d, d['best'][fs[rng.integers(len(fs))]])
        jit.append(s)
    out[f'delta={delta}'] = dict(fires=len(F), rescue=sum(x > 0 for x in g), brk=sum(x < 0 for x in g), gain=sum(g),
                                 half0=sum(x for (d, _), x in zip(F, g) if d['h'] == 0), half1=sum(x for (d, _), x in zip(F, g) if d['h'] == 1),
                                 jitter_mean=round(float(np.mean(jit)), 2), jitter_p95=float(np.quantile(jit, .95)))
json.dump(out, open('research/r1212/a_xf_rule.json', 'w'), indent=1); print(json.dumps(out, indent=1))
