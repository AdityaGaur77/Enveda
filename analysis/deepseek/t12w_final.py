"""T12_WEIGHTS final: the CP-multiplier family, its permutation null, and a paired bootstrap.

Question: does raising the CP weight (the only fit-consistent direction found) beat
  (a) a matched random-jitter control on the same support/total, and
  (b) a within-group permutation null that destroys CP's link to the truth while keeping
      everything else (base order, groups, other model columns, the fit->test procedure) fixed?
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L

W = Path('analysis/deepseek/work')
SEED = 1215
DRAWS = 2000
PERM = 400
CS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5, 9.0, 12.0]


def build(mode):
    D = L.load()
    recs = [L.prep(d, d['san'] if mode == 'san' else d['nn']) for d in D]
    fit = np.array([r['h'] == 0 for r in recs])
    return recs, fit


def mrr_fast(recs, lams):
    """lams: (n,4). Returns (n, n_lists) MRR matrix, vectorised over lams."""
    n = lams.shape[0]
    out = np.zeros((n, len(recs)))
    for j, rec in enumerate(recs):
        tr = rec['tr0']
        if tr is None:
            continue
        base = float(1.0 / tr) if tr <= 25 else 0.0
        out[:, j] = base
        for g in rec['gs']:
            if g['tpos'] is None:
                continue
            fused = g['zb'][None, :] + lams @ g['Zg'].T          # (n, members)
            # stable descending sort: pos = #strictly greater + #equal appearing earlier
            gt = fused[:, g['tpos']]
            greater = (fused > gt[:, None]).sum(1)
            eq_before = (fused[:, :g['tpos']] == gt[:, None]).sum(1)
            pos = greater + eq_before
            slot = g['slots'][np.clip(pos, 0, len(g['slots']) - 1)]
            out[:, j] = np.where(slot + 1 <= 25, 1.0 / (slot + 1.0), 0.0)
            break
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {}
    for mode in ('san', 'nnpop'):
        recs, fit = build(mode)
        ship = L.mrr_all(recs, L.SHIP_A)
        assert np.allclose(ship, mrr_fast(recs, L.SHIP_A[None, :])[0]), 'fast != slow'
        fam = np.array([L.SHIP_A * np.array([1., 1., c, 1.]) for c in CS])
        M = mrr_fast(recs, fam) - ship[None, :]
        i = int(np.argmax(M[:, fit].sum(1)))
        d = M[i]
        # matched jitter: same support, same total
        lam = fam[i]
        sup = np.flatnonzero(lam > 0)
        rd = rng.dirichlet(np.ones(len(sup)), size=DRAWS) * lam.sum()
        Dm = np.zeros((DRAWS, 4)); Dm[:, sup] = rd
        jd = (mrr_fast(recs, Dm) - ship[None, :])[:, ~fit].sum(1)
        # permutation null: shuffle the CP column inside every group, rerun the SAME procedure
        objs = []
        for rep in range(PERM):
            R2 = []
            for rec in recs:
                gs = []
                for g in rec['gs']:
                    Z = g['Zg'].copy()
                    k = len(g['slots'])
                    p = rng.permutation(k)
                    Z[:, 2] = Z[p, 2]
                    gs.append(dict(g, Zg=Z))
                R2.append(dict(rec, gs=gs))
            Mp = mrr_fast(R2, fam) - ship[None, :]
            k = int(np.argmax(Mp[:, fit].sum(1)))
            objs.append(Mp[k, ~fit].sum())
            objs.append(Mp[:, ~fit].sum(1).max())
        objs = np.asarray(objs).reshape(PERM, 2)
        # paired bootstrap over test lists for the chosen c
        dt = d[~fit]
        bs = rng.choice(dt, size=(4000, len(dt)), replace=True).sum(1)
        print(f'== {mode}')
        for c, row in zip(CS, M):
            print(f'   CP x{c:<5} lam {np.round(L.SHIP_A * np.array([1.,1.,c,1.]),3)} '
                  f'all {row.sum():+.3f} fit {row[fit].sum():+.3f} test {row[~fit].sum():+.3f} '
                  f'moved {(np.abs(row) > 1e-12).sum()} +{(row > 1e-12).sum()}/-{(row < -1e-12).sum()}')
        print(f'  chosen c={CS[i]} fit {d[fit].sum():+.3f} test {d[~fit].sum():+.3f}')
        print(f'  matched jitter (support CPx{c}) test mean {jd.mean():+.3f} p95 {np.quantile(jd,.95):+.3f} '
              f'p {(np.sum(jd >= d[~fit].sum()-1e-12)+1)/(DRAWS+1):.3f}')
        print(f'  permutation null, fit-selected test: mean {objs[:,0].mean():+.3f} '
              f'p95 {np.quantile(objs[:,0],.95):+.3f} p {(np.sum(objs[:,0] >= d[~fit].sum()-1e-12)+1)/(PERM+1):.3f}')
        print(f'  permutation null, ORACLE over family (max test): p95 {np.quantile(objs[:,1],.95):+.3f}')
        print(f'  paired bootstrap test gain: mean {bs.mean():+.3f} '
              f'[{np.quantile(bs,.025):+.3f}, {np.quantile(bs,.975):+.3f}] '
              f'P(<=0) {float((bs <= 0).mean()):.3f}')
        res[mode] = dict(c=CS[i], lam=[round(float(x), 4) for x in fam[i]],
                         fit=float(d[fit].sum()), test=float(d[~fit].sum()), units=float(d.sum()),
                         moved=int((np.abs(d) > 1e-12).sum()), fix=int((d > 1e-12).sum()),
                         hurt=int((d < -1e-12).sum()),
                         jit_mean=float(jd.mean()), jit_p95=float(np.quantile(jd, .95)),
                         jit_p=float((np.sum(jd >= d[~fit].sum() - 1e-12) + 1) / (DRAWS + 1)),
                         perm_mean=float(objs[:, 0].mean()), perm_p95=float(np.quantile(objs[:, 0], .95)),
                         perm_p=float((np.sum(objs[:, 0] >= d[~fit].sum() - 1e-12) + 1) / (PERM + 1)),
                         perm_oracle_p95=float(np.quantile(objs[:, 1], .95)),
                         boot_lo=float(np.quantile(bs, .025)), boot_hi=float(np.quantile(bs, .975)),
                         boot_p=float((bs <= 0).mean()),
                         family=[dict(c=c, fit=float(r[fit].sum()), test=float(r[~fit].sum())) for c, r in zip(CS, M)])
    (W / 't12w_final.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
