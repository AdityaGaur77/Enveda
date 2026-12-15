"""T12_WEIGHTS / C: price the second weight-sensitive variant -- arm a gated by fused > 0.

One-line change on cell 41: line 69 `if arm == 'b' and not fused > 0:` -> `if not fused > 0:`.
Everything else (agreed-first pick, cap) unchanged. Lambda refit on the md5 fit half; matched random
control; cap sensitivity at 4/5/15 lists (the notebook probes 15 of ~400 molecules).
"""
import itertools, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L
from t12w_armA import arm_a_pool

W = Path('analysis/deepseek/work')
SHIP = np.array([0.48, 0.22, 0.16, 0.14])
SEED = 1218
DRAWS = 2000


def eval_g(recs, lam, gate=True):
    """agreed-first pick; fire only if fused(lam) > 0 when gate."""
    out, met, fires = [], [], []
    lam = np.asarray(lam, float)
    for rec in recs:
        P = rec['P']
        p = None
        if P is not None and P['pool']:
            rows = sorted([(-q['agreed'], -float(q['dmarg'] @ lam), q['j'], q) for q in P['pool']],
                          key=lambda t: (t[0], t[1], t[2]))
            for _, _, _, q in rows:
                if q['key'] is not None and q['key'] != P['mkeys'][0]:
                    p = q
                    break
        if p is None:
            out.append(0.0); met.append(-1e9); fires.append(False); continue
        fused = float(lam @ p['dmarg'])
        if gate and not fused > 0:
            out.append(0.0); met.append(-1e9); fires.append(False); continue
        met.append(p['agreed']); fires.append(True)
        lead_is = (P['mkeys'][0] == rec['tkey'])
        out.append(1.0 if p['key'] == rec['tkey'] else (-1.0 if lead_is else 0.0))
    return np.array(out), np.array(met), np.array(fires)


def main():
    rng = np.random.default_rng(SEED)
    D = L.load()
    steps = [i / 20 for i in range(21)]
    pts = [p for p in itertools.product(steps, repeat=3) if p[0] + p[1] + p[2] <= 1 + 1e-9]
    G = np.array([(a, b, c, round(1 - a - b - c, 4)) for a, b, c in pts], float)
    res = {}
    for mode in ('san', 'nnpop'):
        recs = []
        for d in D:
            P = arm_a_pool(d, d['san'] if mode == 'san' else d['nn'])
            if P is not None:
                recs.append(dict(qk=d['qk'], h=d['h'], tkey=d['tkey'], P=P))
        fit = np.array([r['h'] == 0 for r in recs])
        v0, m0, f0 = eval_g(recs, SHIP, gate=False)
        vS, mS, fS = eval_g(recs, SHIP, gate=True)
        Mv = np.vstack([eval_g(recs, g, True)[0] for g in G])
        Mm = np.vstack([eval_g(recs, g, True)[1] for g in G])
        i = int(np.argmax(Mv[:, fit].sum(1)))
        j = int(np.argmax(Mm[:, fit].sum(1)))
        lam = G[i]
        sup = np.flatnonzero(lam > 0)
        rd = rng.dirichlet(np.ones(len(sup)), size=DRAWS) * lam.sum()
        Dm = np.zeros((DRAWS, 4)); Dm[:, sup] = rd
        jd = np.array([eval_g(recs, x, True)[0][~fit].sum() for x in Dm])
        cap = {}
        for K in (4, 5, 15):
            for tag, v, m in (('A_uncapped', v0, m0), ('G_shipped', vS, mS), ('G_fit', Mv[i], Mm[i])):
                idx = np.argsort(-m)[:K]
                cap.setdefault(tag, {})[K] = dict(net=float(v[idx].sum()),
                                                 fix=int((v[idx] > 0).sum()), brk=int((v[idx] < 0).sum()))
        print(f'== {mode}')
        print(f'  A (no gate)        fires {int(f0.sum())} net {v0.sum():+.1f} fit {v0[fit].sum():+.1f} '
              f'test {v0[~fit].sum():+.1f} fix {(v0>0).sum()} brk {(v0<0).sum()}')
        print(f'  G (fused>0, ship)  fires {int(fS.sum())} net {vS.sum():+.1f} fit {vS[fit].sum():+.1f} '
              f'test {vS[~fit].sum():+.1f} fix {(vS>0).sum()} brk {(vS<0).sum()}')
        print(f'  G fit-selected lam {np.round(G[j],3)} (by pick-count) / {np.round(lam,3)} (by net) '
              f'fit {Mv[i, fit].sum():+.1f} test {Mv[i, ~fit].sum():+.1f}')
        print(f'  matched random-lam test mean {jd.mean():+.2f} p95 {np.quantile(jd,.95):+.2f} '
              f'p {(np.sum(jd >= Mv[i,~fit].sum()-1e-12)+1)/(DRAWS+1):.2f}')
        print(f'  cap sensitivity: {json.dumps(cap)}')
        res[mode] = dict(A=dict(net=float(v0.sum()), fit=float(v0[fit].sum()), test=float(v0[~fit].sum()),
                                fix=int((v0 > 0).sum()), brk=int((v0 < 0).sum()), fires=int(f0.sum())),
                         G_ship=dict(net=float(vS.sum()), fit=float(vS[fit].sum()), test=float(vS[~fit].sum()),
                                     fix=int((vS > 0).sum()), brk=int((vS < 0).sum()), fires=int(fS.sum())),
                         G_fit=dict(lam=[round(float(x), 4) for x in lam], fit=float(Mv[i, fit].sum()),
                                    test=float(Mv[i, ~fit].sum())),
                         jit_mean=float(jd.mean()), jit_p95=float(np.quantile(jd, .95)),
                         jit_p=float((np.sum(jd >= Mv[i, ~fit].sum() - 1e-12) + 1) / (DRAWS + 1)),
                         cap=cap)
    (W / 't12w_gate.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
