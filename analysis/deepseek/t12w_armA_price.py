"""T12_WEIGHTS / B: price the only weight-sensitive variant of the r2w rule.

Rule A (shipped): pick the same-formula challenger by (-agreed, -fused, index). lam can only break an
exact `agreed` tie -> measured inert (t12w_armA.py: 0 of 116 lists move over 1,978 lam).
Rule F(lam)     : pick by (-fused, -agreed, index)  i.e. let the e160 weights rank the challengers.

Truth rank-1 economics, accuracy units: +1 fix (truth was the challenger), -1 break (truth was the
leader), 0 otherwise. md5 halves; cap sensitivity (the notebook probes C2_CAP=15 of ~400 molecules);
matched random-lam control; within-list permutation of the 4 score columns as a mechanism null.
"""
import itertools, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L
from t12w_armA import arm_a_pool, z25, BAD

W = Path('analysis/deepseek/work')
SHIP = np.array([0.48, 0.22, 0.16, 0.14])
SEED = 1217
DRAWS = 2000
PERM = 400


def evaluate(recs, lam, key='fused'):
    """Per-list outcome (+1 fix / -1 break / 0), the metric and the leader-truth flag."""
    out, met, was_truth, fires = [], [], [], []
    lam = np.asarray(lam, float)
    for rec in recs:
        P = rec['P']
        if P is None or not P['pool']:
            out.append(0.0); met.append(-1e9); was_truth.append(False); fires.append(False)
            continue
        rows = []
        for p in P['pool']:
            ag, fu = p['agreed'], float(p['dmarg'] @ lam)
            rows.append(((-fu, -ag, p['j']) if key == 'fused' else (-ag, -fu, p['j']), p))
        rows.sort(key=lambda t: t[0])
        p = None
        for _, q in rows:
            if q['key'] is not None and q['key'] != P['mkeys'][0]:
                p = q
                break
        if p is None:
            out.append(0.0); met.append(-1e9); was_truth.append(False); fires.append(False)
            continue
        m = float(lam @ p['dmarg']) if key == 'fused' else p['agreed']
        met.append(m); fires.append(True)
        lead_is = (P['mkeys'][0] == rec['tkey'])
        was_truth.append(lead_is)
        out.append(1.0 if p['key'] == rec['tkey'] else (-1.0 if lead_is else 0.0))
    return np.array(out), np.array(met), np.array(was_truth), np.array(fires)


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
                P['keys'] = P['keys']
                recs.append(dict(qk=d['qk'], h=d['h'], tkey=d['tkey'], P=P))
        fit = np.array([r['h'] == 0 for r in recs])
        vA, mA, la, fA = evaluate(recs, SHIP, 'agreed')
        vF, mF, _, fF = evaluate(recs, SHIP, 'fused')
        M = np.vstack([evaluate(recs, lam, 'fused')[0] for lam in G])
        fitd, testd = M[:, fit].sum(1), M[:, ~fit].sum(1)
        i = int(np.argmax(fitd))
        # matched random-lam control for the chosen vector's support/total
        lam = G[i]
        sup = np.flatnonzero(lam > 0)
        rd = rng.dirichlet(np.ones(len(sup)), size=DRAWS) * lam.sum()
        Dm = np.zeros((DRAWS, 4)); Dm[:, sup] = rd
        jd = np.array([evaluate(recs, x, 'fused')[0][~fit].sum() for x in Dm])
        # procedure control: random lam, fit-selected, same budget as the grid
        proc, orac = [], []
        for _ in range(60):
            rl = rng.dirichlet(np.ones(4), size=200)
            RM = np.vstack([evaluate(recs, x, 'fused')[0] for x in rl])
            k = int(np.argmax(RM[:, fit].sum(1)))
            proc.append(RM[k, ~fit].sum())
            orac.append(RM[:, ~fit].sum(1).max())
        # mechanism null: permute the pool's dmarg rows (breaks the score<->candidate link,
        # keeps the pool, the agreed order and the fit->test procedure fixed)
        permd = []
        for _ in range(PERM):
            recs3 = []
            for r in recs:
                P = dict(r['P'])
                if P['pool']:
                    sh = rng.permutation(len(P['pool']))
                    dm = [P['pool'][k]['dmarg'] for k in sh]
                    P['pool'] = [dict(q, dmarg=dm[j]) for j, q in enumerate(P['pool'])]
                recs3.append(dict(r, P=P))
            RM = np.vstack([evaluate(recs3, x, 'fused')[0] for x in G[::7]])
            k = int(np.argmax(RM[:, fit].sum(1)))
            permd.append(RM[k, ~fit].sum())
        permd = np.asarray(permd)
        cap = {}
        for K in (4, 5, 15):
            a_idx = np.argsort(-mA)[:K]
            f_idx = np.argsort(-mF)[:K]
            cap[K] = dict(ruleA=float(vA[a_idx].sum()), ruleF=float(vF[f_idx].sum()),
                          fixA=int((vA[a_idx] > 0).sum()), brkA=int((vA[a_idx] < 0).sum()),
                          fixF=int((vF[f_idx] > 0).sum()), brkF=int((vF[f_idx] < 0).sum()))
        print(f'== {mode}  lists {len(recs)} fit {fit.sum()} test {(~fit).sum()}')
        print(f'  rule A (shipped, agreed-first): fires {int(fA.sum())} net {vA.sum():+.1f} '
              f'fit {vA[fit].sum():+.1f} test {vA[~fit].sum():+.1f} fix {(vA>0).sum()} brk {(vA<0).sum()}')
        print(f'  rule F (shipped lam, fused-first): fires {int(fF.sum())} net {vF.sum():+.1f} '
              f'fit {vF[fit].sum():+.1f} test {vF[~fit].sum():+.1f}')
        print(f'  rule F fit-selected lam {np.round(lam,3)} fit {fitd[i]:+.1f} test {testd[i]:+.1f}')
        print(f'  matched random-lam test mean {jd.mean():+.2f} p95 {np.quantile(jd,.95):+.2f} '
              f'p {(np.sum(jd >= testd[i]-1e-12)+1)/(DRAWS+1):.2f}')
        print(f'  random-lam fit-selected test mean {np.mean(proc):+.2f} p95 {np.quantile(proc,.95):+.2f} '
              f'p {(np.sum(np.asarray(proc) >= testd[i]-1e-12)+1)/(len(proc)+1):.2f}')
        print(f'  dmarg-permutation null fit-selected test: mean {permd.mean():+.2f} '
              f'p95 {np.quantile(permd,.95):+.2f} p {(np.sum(permd >= testd[i]-1e-12)+1)/(len(permd)+1):.2f}')
        print(f'  cap sensitivity: {json.dumps(cap)}')
        res[mode] = dict(ruleA=dict(net=float(vA.sum()), fit=float(vA[fit].sum()), test=float(vA[~fit].sum()),
                                    fix=int((vA > 0).sum()), brk=int((vA < 0).sum()), fires=int(fA.sum())),
                         ruleF_ship=dict(net=float(vF.sum()), fit=float(vF[fit].sum()),
                                         test=float(vF[~fit].sum())),
                         fit_sel=dict(lam=[round(float(x), 4) for x in lam], fit=float(fitd[i]),
                                      test=float(testd[i])),
                         jit_mean=float(jd.mean()), jit_p95=float(np.quantile(jd, .95)),
                         jit_p=float((np.sum(jd >= testd[i] - 1e-12) + 1) / (DRAWS + 1)),
                         proc_mean=float(np.mean(proc)), proc_p95=float(np.quantile(proc, .95)),
                         proc_p=float((np.sum(np.asarray(proc) >= testd[i] - 1e-12) + 1) / (len(proc) + 1)),
                         perm_mean=float(permd.mean()), perm_p95=float(np.quantile(permd, .95)),
                         perm_p=float((np.sum(permd >= testd[i] - 1e-12) + 1) / (len(permd) + 1)),
                         cap=cap)
    (W / 't12w_armA_price.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
