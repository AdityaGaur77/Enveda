"""T12_WEIGHTS: arm prices (4-model exact, 5/6-model stand-in) on r5 clean with jitter controls."""
import itertools, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import t12w_lib as L

W = Path('analysis/deepseek/work')
SEED = 1212
DRAWS = 2000


def run(recs, arms, ref, rng, draws=DRAWS):
    ship = L.mrr_all(recs, ref)
    h = np.array([r['h'] for r in recs])
    fit = h == 0
    out = []
    for a in arms:
        lam = np.asarray(a['lam'], float)
        d = L.mrr_all(recs, lam) - ship
        sup = np.flatnonzero(lam > 0)
        tot = lam.sum()
        if len(sup) == 0:
            p95, pg, mean = 0.0, 1.0, 0.0
        else:
            rd = rng.dirichlet(np.ones(len(sup)), size=draws) * tot
            Dm = np.zeros((draws, 4))
            Dm[:, sup] = rd
            jd = np.array([(L.mrr_all(recs, Dm[j]) - ship)[~fit].sum() for j in range(draws)])
            p95, mean = float(np.quantile(jd, .95)), float(jd.mean())
            pg = float((np.sum(jd >= d[~fit].sum() - 1e-12) + 1) / (draws + 1))
        out.append(dict(name=a['name'], lam=[round(float(x), 4) for x in lam],
                        units=round(float(d.sum()), 4), fit=round(float(d[fit].sum()), 4),
                        test=round(float(d[~fit].sum()), 4),
                        test_fix=int(sum(x > 1e-12 for x in d[~fit])),
                        test_hurt=int(sum(x < -1e-12 for x in d[~fit])),
                        test_moved=int(sum(abs(x) > 1e-12 for x in d[~fit])),
                        jit_mean=round(mean, 4), jit_p95=round(p95, 4), p_ge=round(pg, 4),
                        n_fit=int(fit.sum()), n_test=int((~fit).sum())))
    return out


def show(rows, prefix='  '):
    for x in rows:
        print(f"{prefix}{x['name']:<24} lam {x['lam']} all {x['units']:+.3f} fit {x['fit']:+.3f} "
              f"test {x['test']:+.3f} ({x['test_fix']}/{x['test_hurt']} of {x['test_moved']}) "
              f"jit95 {x['jit_p95']:+.3f} p {x['p_ge']:.3f}")


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    D = L.load()
    res = {}
    for mode in ('san', 'nnpop'):
        recs = [L.prep(d, d['san'] if mode == 'san' else d['nn']) for d in D]
        arms = [
            dict(name='shipped 4-model', lam=[.48, .22, .16, .14]),
            dict(name='V11=.0 renorm', lam=[.56, .256, .184, 0.]),
            dict(name='V11=.0 no renorm', lam=[.48, .22, .16, 0.]),
            dict(name='CP-heavy fit-winner', lam=[.4, .4, 1.2, 0.]),
            dict(name='CP-heavy oracle-test', lam=[.5, 0., 1.2, .3]),
            dict(name='equal 4', lam=[.25, .25, .25, .25]),
            dict(name='V10-heavy', lam=[.6, .15, .15, .1]),
            dict(name='V10+V11 only', lam=[.7, 0., 0., .3]),
            dict(name='V11-heavy', lam=[.3, .1, .1, .5]),
        ]
        rows = run(recs, arms, L.SHIP_A, rng)
        print('==', mode, 'shipped4 MRR', round(float(L.mrr_all(recs, L.SHIP_A).sum()), 3),
              'base', round(float(L.mrr_all(recs, np.zeros(4)).sum()), 3),
              'ceiling', round(float(L.ceiling(recs).sum()), 3))
        show(rows)
        res[mode] = rows
        print('  seconds', round(time.time() - t0, 1))

    stand = {}
    for setname, spec_w, ship in (('6-model', .50, L.SHIP_6), ('5-model', .34, L.SHIP_5)):
        recs = []
        for d in D:
            rec = L.prep(d, d['nn'])
            o = np.argsort(-d['nn'], kind='stable')[:25]
            for g in rec['gs']:
                g['zb'] = g['zb'] + spec_w * L.z(d['san'][o][g['slots']])
            recs.append(rec)
        tot = 1.0 - spec_w
        unit = ship / ship.sum()
        arms = [
            dict(name='shipped shape', lam=list(ship)),
            dict(name='neural-average', lam=[tot / 4] * 4),
            dict(name='V10-heavy', lam=list(tot * np.array([.50, .20, .20, .10]))),
            dict(name='V11=0', lam=list(tot * np.array([.60, .25, .15, 0.]))),
            dict(name='CP-heavy', lam=list(unit * np.array([1.5, 1.5, 4., 0.]) / (unit * np.array([1.5, 1.5, 4., 0.])).sum() * tot)),
        ]
        rows = run(recs, arms, np.asarray(ship, float), rng)
        print(f'== stand-in {setname} (spectral slot {spec_w} = sanpier, neural total {tot}); shipped-shape MRR '
              f'{float(L.mrr_all(recs, ship).sum()):.3f}', 'ceiling', round(float(L.ceiling(recs).sum()), 3))
        show(rows)
        steps = [i / 20 for i in range(21)]
        pts = [(a, b_, c_) for a, b_, c_ in itertools.product(steps, repeat=3) if a + b_ + c_ <= 1 + 1e-9]
        G = np.array([[tot * (a, b_, c_, round(1 - a - b_ - c_, 4))[i] for i in range(4)] for a, b_, c_ in pts])
        shipm = L.mrr_all(recs, np.asarray(ship, float))
        M = np.vstack([L.mrr_all(recs, g) for g in G]) - shipm[None, :]
        fit = np.array([r['h'] == 0 for r in recs])
        i = int(np.argmax(M[:, fit].sum(1)))
        proc = []
        for _ in range(100):
            rl = rng.dirichlet(np.ones(4), size=200) * tot
            RM = np.vstack([L.mrr_all(recs, lam) for lam in rl]) - shipm[None, :]
            k = int(np.argmax(RM[:, fit].sum(1)))
            proc.append(RM[k, ~fit].sum())
        proc = np.asarray(proc)
        print(f'  fit-selected shape {np.round(G[i],3)} fit {M[i, fit].sum():+.3f} test {M[i, ~fit].sum():+.3f} '
              f'| random-fit-selected test mean {proc.mean():+.3f} p95 {np.quantile(proc,.95):+.3f} '
              f'p {float((np.sum(proc >= M[i, ~fit].sum()-1e-12)+1)/(len(proc)+1)):.3f}')
        stand[setname] = dict(best=dict(lam=[round(float(y), 4) for y in G[i]], fit=float(M[i, fit].sum()),
                                        test=float(M[i, ~fit].sum())),
                              proc_mean=float(proc.mean()), proc_p95=float(np.quantile(proc, .95)), rows=rows)
    res['stand'] = stand
    (W / 't12w_arms.json').write_text(json.dumps(res, indent=1))
    print('wrote', W / 't12w_arms.json', 'seconds', round(time.time() - t0, 1))


if __name__ == '__main__':
    main()
