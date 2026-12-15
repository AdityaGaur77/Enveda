"""Does the JOINT (set-level) signal add anything beyond a per-molecule LOTUS prior? (2026-11-08)
base2 = base + 0.5 z(global-LOTUS-size bonus)  (per-molecule prior, no set info)
lift(c) = log1p(sum W_self over taxa) - log1p(sum W_global over taxa)  (W_self from other molecules' candidate probs)
final = base2 + gamma z(lift). Also oracle lift (W from other truths) as an upper bound.
py -3.11 -I -X utf8 analysis/cooccur/lift.py -> work/cooccur/lift.json
"""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, r'C:/Users/adity/Downloads/Enveda/analysis/cooccur')
import cooccur as C  # noqa: E402


def prior(D, lvl):
    Wo, _ = C.taxon_weights(D, [d['base'] for d in D], lvl)
    tot = sum(Wo.values()); gs = C.GSIZE[lvl]; s = sum(gs.values())
    return Counter({t: v * tot / s for t, v in gs.items()})


def run(D, lvl='genus', gamma=0.5, oracle=False):
    G = prior(D, lvl)
    b2 = []
    for d in D:
        g = C.bonus_from(G, d['keys'], lvl, 'sum')
        b2.append(d['base'] + 0.5 * C.z(g) if g.any() else d['base'].copy())
    if oracle:
        W = Counter(t for d in D for t in C.TAX[lvl][d['keys'][d['ti']]])
        per = [{t: 1.0 for t in C.TAX[lvl][d['keys'][d['ti']]]} for d in D]
        G = Counter({t: v * sum(W.values()) / sum(G.values()) for t, v in G.items()})
    else:
        W, per = C.taxon_weights(D, b2, lvl)
    out = []
    for i, d in enumerate(D):
        a = C.bonus_from(W, d['keys'], lvl, 'sum', per[i]); g = C.bonus_from(G, d['keys'], lvl, 'sum')
        lift = a - g
        out.append(b2[i] + gamma * C.z(lift) if np.any(lift) else b2[i])
    m0 = C.mrr_of(D, [d['base'] for d in D]); m2 = C.mrr_of(D, b2); m3 = C.mrr_of(D, out)
    return dict(n=len(D), base=float(m0.mean()), prior=float(m2.mean()), joint=float(m3.mean()), joint_minus_prior=C.boot(m3 - m2))


def main():
    P = C.load_panel(); H = C.load_hard(); rep = {}
    tk = [C.TAX['genus'][d['keys'][d['ti']]] for d in H]
    big = [g for g, c in Counter(t for s in tk for t in s).items() if c >= 25]
    sets = {'panel': P, 'hard_np': H}
    r = np.random.default_rng(7)
    for k in range(5):
        gs = set(r.choice(big, 6, replace=False))
        sets[f'fewplant{k}'] = [H[i] for i in range(len(H)) if tk[i] & gs]
    for nm, D in sets.items():
        for lvl in ('genus', 'family'):
            for orc in (False, True):
                x = run(D, lvl, 0.5, orc); rep[f'{nm}_{lvl}_{"oracle" if orc else "self"}'] = x
                j = x['joint_minus_prior']
                print(f"{nm:10s} {lvl:6s} {'ORACLE' if orc else 'self  '} n={x['n']:4d} base {x['base']:.4f} prior {x['prior']:.4f} "
                      f"joint {x['joint']:.4f} joint-prior {j[0]:+.4f} [{j[1]:+.4f},{j[2]:+.4f}]")
    json.dump(rep, open(f'{C.OUT}/lift.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
