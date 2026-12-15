"""TTA evaluation: 1 view vs 4-8 averaged views of the first-stage query spectrum.

Reads analysis/deepseek/work/tta/cands.parquet (tta_build.py). For every view ensemble it
ranks the WHOLE +-10 ppm pool window (710k pool, hardbench np stratum) and reports
recall@25, MRR@25 and top-1 of the first-stage order, plus paired molecule bootstrap.

Two orders:
  full  = the frozen v19 first-stage proxy of hardbench: z(neural over window) + 0.15 * popularity
  nn    = neural score alone (z within window), no popularity term
Ensembles:
  mean  = average of the raw scorer over the views (the standard TTA mean)
  zmean = average of the per-view within-window z-scores (scale-free variant)

Run: python analysis/deepseek/tta_eval.py [--boot 10000]
"""
import argparse
import json

import numpy as np
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/analysis/deepseek/work/tta'
META = json.load(open(f'{W}/build_meta.json'))
VIEWS = META['views']
POP_MU = META['pop_mu']

ENS = {
    '1v':      ['base'],
    '2v':      ['base', 'drop20a'],
    '4v':      ['base', 'drop20a', 'top25', 'linear'],
    '6v':      ['base', 'drop20a', 'top25', 'linear', 'noprec', 'jit15a'],
    '8v':      VIEWS,
    'aug6':    ['drop20a', 'drop20b', 'linear', 'top25', 'noprec', 'jit15a'],
    'aug7':    ['drop20a', 'drop20b', 'linear', 'top25', 'noprec', 'jit15a', 'jit15b'],
    'jit_only': ['jit15a', 'jit15b'],
}


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def ranks_for(C, cols, rule, mu=POP_MU):
    """C: one molecule's rows. Returns truth rank 1-based."""
    S = np.stack([C['s_' + c].values.astype(np.float64) for c in cols], 1)
    if rule == 'mean':
        s = S.mean(1)
    elif rule == 'zmean':
        s = np.stack([zs(S[:, i]) for i in range(S.shape[1])], 1).mean(1)
    elif rule == 'rankmean':
        R = np.stack([stable_rank(S[:, i]) for i in range(S.shape[1])], 1)
        s = -R.mean(1)
    else:
        raise ValueError(rule)
    eng = zs(s) + (mu * C['pop'].values if mu else 0.0)
    order = np.argsort(-eng, kind='stable')
    ti = int(np.where(C['is_truth'].values == 1)[0][0])
    return int(np.where(order == ti)[0][0]) + 1


def metrics(ranks):
    r = np.asarray(ranks, np.float64)
    return dict(recall25=float((r <= 25).mean()), mrr25=float(np.where(r <= 25, 1.0 / r, 0.0).mean()),
                top1=float((r == 1).mean()), mrr_full=float((1.0 / r).mean()), n=int(len(r)))


def boot_delta(a, b, n_boot, seed=20261202):
    """a, b: per-molecule metric arrays (paired). Returns mean delta and 95% CI of the mean delta."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(1)
    return dict(delta=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                p_worse=float((bs <= 0).mean()))


def stable_rank(x):
    order = np.argsort(-np.asarray(x, np.float64), kind='stable')
    r = np.empty(len(x), int)
    r[order] = np.arange(1, len(x) + 1)
    return r


def rrf_order(scores, weight=0.25, offset=3.0):
    """Verbatim ranking.rrf_order of the shipped notebook (p514-kz cell 7)."""
    n = len(scores)
    base = np.arange(1, n + 1)
    if weight == 0:
        return np.arange(n)
    r = stable_rank(scores)
    return np.argsort(-(1 / (offset + base) + weight / (offset + r)), kind='stable')


def list25(C, cols, rule='mean', weight=0.25, offset=3.0):
    """Deployable surface: the frozen 25-row list is the 1-view window order' top 25.

    Returns (baseline ranks, rrf-fused ranks, neural-only ranks) of the truth inside that list,
    or None when the truth is not in the frozen 25 (that bucket cannot be recovered here)."""
    g = C
    s1 = g['s_base'].values.astype(np.float64)
    base_order = np.argsort(-(zs(s1) + POP_MU * g['pop'].values), kind='stable')
    keep = base_order[:25]
    ti = int(np.where(g['is_truth'].values == 1)[0][0])
    pos = int(np.where(keep == ti)[0][0]) if ti in set(keep.tolist()) else None
    if pos is None:
        return None
    sub = g.iloc[keep]
    S = np.stack([sub['s_' + c].values.astype(np.float64) for c in cols], 1)
    sc = S.mean(1) if rule == 'mean' else np.stack([zs(S[:, i]) for i in range(S.shape[1])], 1).mean(1)
    fused = rrf_order(sc, weight, offset)
    neur = np.argsort(-sc, kind='stable')
    def rk(order):
        return int(np.where(order == pos)[0][0]) + 1
    return pos + 1, rk(fused), rk(neur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boot', type=int, default=10000)
    a = ap.parse_args()
    C = pd.read_parquet(f'{W}/cands.parquet')
    mids = C.mid.drop_duplicates().tolist()
    res = {}
    per_mol = {}

    for order, mu in (('full', POP_MU), ('nn', 0.0)):
        for rule in ('mean', 'zmean', 'rankmean'):
            for name, cols in ENS.items():
                key = f'{order}|{rule}|{name}'
                rk = {}
                for mid, g in C.groupby('mid', sort=False):
                    rk[mid] = ranks_for(g, cols, rule, mu)
                r = np.array([rk[m] for m in mids], np.float64)
                res[key] = metrics(r)
                per_mol[key] = r
        # singles are rule-independent except base; report them once under 'mean'
        for v in VIEWS:
            key = f'{order}|mean|single:{v}'
            rk = {}
            for mid, g in C.groupby('mid', sort=False):
                rk[mid] = ranks_for(g, [v], 'mean', mu)
            r = np.array([rk[m] for m in mids], np.float64)
            res[key] = metrics(r)
            per_mol[key] = r

    # deltas vs the 1-view order of the same rule family
    deltas = {}
    for key, r in per_mol.items():
        order, rule, name = key.split('|')
        if name == '1v':
            continue
        base = per_mol[f'{order}|{rule}|1v']
        m_new = np.where(r <= 25, 1.0 / r, 0.0)
        m_base = np.where(base <= 25, 1.0 / base, 0.0)
        d = boot_delta(m_new, m_base, a.boot)
        d['recall_delta'] = float((r <= 25).mean() - (base <= 25).mean())
        d['top1_delta'] = float((r == 1).mean() - (base == 1).mean())
        d['better'] = int((r < base).sum())
        d['worse'] = int((r > base).sum())
        d['same'] = int((r == base).sum())
        d['fixed_over25'] = int(((r <= 25) & (base > 25)).sum())
        d['broke_over25'] = int(((r > 25) & (base <= 25)).sum())
        d['base_over25_n'] = int((base > 25).sum())
        deltas[key] = d

    # strata of the base order
    base = per_mol['full|mean|1v']
    strata = {
        'all': np.ones(len(mids), bool),
        'base_r1': base == 1,
        'base_r2_5': (base >= 2) & (base <= 5),
        'base_r6_25': (base >= 6) & (base <= 25),
        'base_gt25': base > 25,
    }
    sub = {}
    for key in ('full|mean|4v', 'full|mean|6v', 'full|mean|8v', 'full|zmean|6v', 'full|mean|aug6'):
        r = per_mol[key]
        sub[key] = {}
        for sname, mask in strata.items():
            if not mask.any():
                continue
            sub[key][sname] = dict(n=int(mask.sum()),
                                   base_mrr=float(np.where(base[mask] <= 25, 1 / base[mask], 0).mean()),
                                   new_mrr=float(np.where(r[mask] <= 25, 1 / r[mask], 0).mean()),
                                   base_recall=float((base[mask] <= 25).mean()),
                                   new_recall=float((r[mask] <= 25).mean()))
    out = dict(meta=META, n_molecules=len(mids), metrics=res, deltas=deltas, strata=sub,
               rank_hist_base={int(k): int(v) for k, v in zip(*np.unique(base, return_counts=True))})

    # ---------- per-view diagnostics: how much do the views disagree?
    def _spear(a, b):
        ra = np.argsort(np.argsort(a))
        rb = np.argsort(np.argsort(b))
        if ra.std() == 0 or rb.std() == 0:
            return np.nan
        return float(np.corrcoef(ra, rb)[0, 1])
    corr = {v: [] for v in VIEWS[1:]}
    trank = {v: [] for v in VIEWS}
    for mid, g in C.groupby('mid', sort=False):
        base_s = g['s_base'].values.astype(np.float64)
        for v in VIEWS:
            s = g['s_' + v].values.astype(np.float64)
            if len(s) > 3 and s.std() > 0 and base_s.std() > 0:
                trank[v].append(ranks_for(g, [v], 'mean', POP_MU))
                if v != 'base':
                    corr[v].append(_spear(s, base_s))
    view_diag = {v: dict(spearman_vs_base=float(np.nanmean(corr[v])) if corr[v] else None,
                         n=int(len(corr[v]))) for v in VIEWS[1:]}
    view_diag['truth_rank_mean'] = {v: float(np.mean(trank[v])) for v in VIEWS}
    view_diag['truth_rank_sd_across_views'] = float(np.std(np.stack([trank[v] for v in VIEWS]), 0).mean())
    out['view_diag'] = view_diag


    # The frozen list here is the 1-view window order's top 25 (the real list comes from engines 1/2/PubChem
    # and is independent of the neural model, so agreement is OVERSTATED: an optimistic bound).
    l25 = {}
    for name in ('2v', '4v', '6v', '8v', 'aug6'):
        for rule in ('mean', 'zmean'):
            b, f, n_ = [], [], []
            for mid, g in C.groupby('mid', sort=False):
                r = list25(g, ENS[name], rule)
                if r is None:
                    continue
                b.append(r[0]); f.append(r[1]); n_.append(r[2])
            b, f, n_ = np.array(b, float), np.array(f, float), np.array(n_, float)
            l25[f'{name}|{rule}'] = dict(
                n=len(b),
                base_mrr=float((1 / b).mean()), rrf_mrr=float((1 / f).mean()), nn_mrr=float((1 / n_).mean()),
                base_top1=float((b == 1).mean()), rrf_top1=float((f == 1).mean()), nn_top1=float((n_ == 1).mean()),
                rrf_delta=boot_delta(1 / f, 1 / b, a.boot), nn_delta=boot_delta(1 / n_, 1 / b, a.boot),
                rrf_better=int((f < b).sum()), rrf_worse=int((f > b).sum()),
                nn_better=int((n_ < b).sum()), nn_worse=int((n_ > b).sum()))
    out['list25'] = l25
    json.dump(out, open(f'{W}/eval.json', 'w'), indent=1)

    # ---------- console table
    print(f'molecules {len(mids)}')
    hdr = f'{"order|rule|ens":28s} {"recall25":>9s} {"mrr25":>7s} {"top1":>6s} {"dMRR":>7s} {"dREC":>7s} {"95% CI":>18s} {"+/-":>9s}'
    print(hdr)
    for key in res:
        if 'single' in key and not key.endswith('single:base'):
            continue
        m = res[key]
        d = deltas.get(key)
        if d:
            print(f'{key:28s} {m["recall25"]:9.4f} {m["mrr25"]:7.4f} {m["top1"]:6.4f} '
                  f'{d["delta"]:+7.4f} {d["recall_delta"]:+7.4f} [{d["lo"]:+.4f},{d["hi"]:+.4f}] '
                  f'{d["better"]:4d}/{d["worse"]:4d}')
        else:
            print(f'{key:28s} {m["recall25"]:9.4f} {m["mrr25"]:7.4f} {m["top1"]:6.4f}')
    print()
    for k, v in sub.items():
        print(k, json.dumps(v))
    print()
    print('--- frozen 25-row list (deployable surface; frozen list = 1-view top 25) ---')
    for k, v in l25.items():
        print(f'{k:12s} n={v["n"]:5d} baseMRR {v["base_mrr"]:.4f} -> rrf {v["rrf_mrr"]:.4f} '
              f'({v["rrf_delta"]["delta"]:+.4f} [{v["rrf_delta"]["lo"]:+.4f},{v["rrf_delta"]["hi"]:+.4f}], '
              f'{v["rrf_better"]}+/{v["rrf_worse"]}-) | neural-only {v["nn_mrr"]:.4f} '
              f'({v["nn_delta"]["delta"]:+.4f}, {v["nn_better"]}+/{v["nn_worse"]}-)')
    print()
    print('base rank hist', out['rank_hist_base'])


if __name__ == '__main__':
    main()
