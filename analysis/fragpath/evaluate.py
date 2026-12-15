"""Gates on dev (scaffold folds 0,1), report on untouched test (folds 2,3,4) for the fragmentation-path pair test.

Feature convention (work/fragpath/feats*.parquet): value = rank-1 candidate minus rank-2 candidate. Evidence for a flip
is -value. Rule: flip rank 1 <-> 2 when -value > tau and baseline gap gapA < g (tau, g tuned on dev for net right-wrong
flips). A flip moves the truth 2 -> 1 (+0.5 RR) or 1 -> 2 (-0.5 RR). Implied dMRR is over ALL bench molecules of the
split (non-pair molecules contribute 0), paired bootstrap over molecules (2000 draws).

Features: L_* path features (real), L_*__lnk{s} (shuffled parent/child atom sets), L_*__ce{s} (shuffled energies),
control (1): mf (MetFrag-lite score diff on the same spectra), pk_dist (per-peak one-candidate-only intensity diff).

work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/fragpath/evaluate.py [--pilot]
"""
import argparse
import json

import numpy as np
import pandas as pd

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/fragpath'
DEV = (0, 1)
PATH = ['L_all', 'L_rise', 'L_dist', 'L_both']
NSEED = 3


def pair_acc(f, tr):
    fav = np.where(tr == 1, f > 0, f < 0)
    nz = f != 0
    return dict(acc=round(float(fav[nz].mean()), 4) if nz.any() else None, n_nonzero=int(nz.sum()), n=int(len(f)))


def flips(f, gap, tau, g):
    return (-f > tau) & (gap < g)


def net(fl, tr):
    return int((fl & (tr == 2)).sum()) - int((fl & (tr == 1)).sum())


def tune(f, gap, tr):
    ev = -f
    pos = np.sort(ev[ev > 0])
    taus = [0.0] + list(np.unique(np.quantile(pos, np.linspace(0, 0.95, 40)))) if len(pos) else [0.0]
    gs = [np.inf] + list(np.quantile(gap, [0.1, 0.2, 0.3, 0.5, 0.7]))
    best = (0, np.inf, np.inf)            # net, tau, g   (default: abstain on everything)
    for t in taus:
        for g in gs:
            n = net(flips(f, gap, t, g), tr)
            if n > best[0]:
                best = (n, float(t), float(g))
    return dict(dev_net=best[0], tau=best[1], g=best[2])


def apply(D, col, gate, n_all, rng_idx):
    f, gap, tr = D[col].fillna(0).values, D.gapA.values, D.truth_rank.values
    fl = flips(f, gap, gate['tau'], gate['g'])
    right, wrong = int((fl & (tr == 2)).sum()), int((fl & (tr == 1)).sum())
    d = np.zeros(n_all)
    d[:len(D)] = np.where(fl, np.where(tr == 2, 0.5, -0.5), 0.0)
    bs = d[rng_idx].mean(1)
    return dict(flips=int(fl.sum()), right=right, wrong=wrong, abstain=round(float(1 - fl.mean()), 4),
                dMRR=round(float(d.mean()), 5), dMRR_ci=[round(float(np.percentile(bs, 2.5)), 5),
                                                        round(float(np.percentile(bs, 97.5)), 5)],
                **pair_acc(f, tr)), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true')
    a = ap.parse_args()
    F = pd.read_parquet(f'{OUT}/feats{"_pilot" if a.pilot else ""}.parquet')
    F = F[F.ok].reset_index(drop=True)
    B = pd.read_parquet(f'{ROOT}/work/siteloc/baseline.parquet', columns=['mid', 'fold']).drop_duplicates('mid')
    rep = dict(n_pairs=int(len(F)), by_split={}, note='pilot' if a.pilot else 'full')
    for ce in ('', '__ce'):
        pass
    cols = ['mf', 'pk_dist'] + PATH
    for split, folds in (('dev', DEV), ('test', (2, 3, 4))):
        Dm = F[F.fold.isin(folds)]
        rep['by_split'][split] = dict(pairs=int(len(Dm)), truth_at_2=int((Dm.truth_rank == 2).sum()),
                                      bench_mols=int(B.fold.isin(folds).sum()),
                                      by_stratum=Dm.groupby('stratum').size().to_dict())
    dev, test = F[F.fold.isin(DEV)].reset_index(drop=True), F[~F.fold.isin(DEV)].reset_index(drop=True)
    n_test_all = int((~B.fold.isin(DEV)).sum())
    if a.pilot:   # pilot: no split, accuracy only
        rep['pair_acc_all'] = {c: pair_acc(F[c].fillna(0).values, F.truth_rank.values) for c in
                               cols + [f'{p}__lnk{s}' for p in PATH for s in range(NSEED)] + [f'{p}__ce{s}' for p in PATH for s in range(NSEED)]}
        rep['secs_median'] = float(F.secs.median()); rep['secs_p95'] = float(F.secs.quantile(0.95))
        json.dump(rep, open(f'{OUT}/report_pilot.json', 'w'), indent=1)
        print(json.dumps(rep, indent=1))
        return
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n_test_all, size=(2000, n_test_all))
    res, dvec = {}, {}

    def run(col, gate=None):
        g = gate or tune(dev[col].fillna(0).values, dev.gapA.values, dev.truth_rank.values)
        r, d = apply(test, col, g, n_test_all, idx)
        r['gate'] = g
        r['dev_acc'] = pair_acc(dev[col].fillna(0).values, dev.truth_rank.values)['acc']
        return r, d

    for c in cols:
        res[c], dvec[c] = run(c)
    prim = max(PATH, key=lambda c: (res[c]['gate']['dev_net'], res[c]['dev_acc'] or 0))
    rep['primary_path_feature_chosen_on_dev'] = prim
    ctl1 = max(['mf', 'pk_dist'], key=lambda c: res[c]['gate']['dev_net'])
    rep['control1_feature_chosen_on_dev'] = ctl1
    for kind in ('lnk', 'ce'):
        for p in PATH:
            for s in range(NSEED):
                c = f'{p}__{kind}{s}'
                res[c], dvec[c] = run(c)                                        # own tuned gate
                res[c + '@realgate'], _ = run(c, res[p]['gate'])                 # real feature's gate
    rep['results_test'] = res
    # summaries
    summ = {}
    for p in PATH:
        summ[p] = dict(real=res[p]['dMRR'], real_ci=res[p]['dMRR_ci'], acc_test=res[p]['acc'],
                       lnk_own=[res[f'{p}__lnk{s}']['dMRR'] for s in range(NSEED)],
                       lnk_acc=[res[f'{p}__lnk{s}']['acc'] for s in range(NSEED)],
                       ce_own=[res[f'{p}__ce{s}']['dMRR'] for s in range(NSEED)],
                       ce_acc=[res[f'{p}__ce{s}']['acc'] for s in range(NSEED)])
    rep['summary'] = summ
    dd = dvec[prim] - dvec[ctl1]
    bs = dd[idx].mean(1)
    rep['primary_minus_control1'] = dict(d=round(float(dd.mean()), 5), ci=[round(float(np.percentile(bs, 2.5)), 5),
                                                                          round(float(np.percentile(bs, 97.5)), 5)])
    # path feature where MetFrag-lite disagrees / is ~tied (does it add beyond per-peak evidence?)
    for split, D in (('dev', dev), ('test', test)):
        m = np.sign(D.mf.fillna(0).values)
        tr = D.truth_rank.values
        mf_right = np.where(tr == 1, m > 0, m < 0)
        rep[f'path_acc_where_mf_wrong_{split}'] = {p: pair_acc(D[p].fillna(0).values[~mf_right], tr[~mf_right]) for p in PATH}
    json.dump(rep, open(f'{OUT}/report.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep.items() if k != 'results_test'}, indent=1, default=float))
    for c in ['mf', 'pk_dist'] + PATH:
        print(c, json.dumps(res[c], default=float))


if __name__ == '__main__':
    main()
