"""Controls A / B / C with the same frozen parents; tune on dev folds, report on untouched test folds.

A : baseline score (baseline.parquet column A, or --base A_nnpop).
B : A re-ranked inside its top T with  z(A) + wb * z(sim)  where sim = modcos-weighted mean over the parents
    (prank <= k, modcos >= tau) of tani or mcs to the candidate; optional scale by the best parent modcos.
C : B + wc * z(site feature)  (site / site_S / site_U; same parents, |delta| > 0.5 Da, missing -> 0 after z).
Molecules without a usable parent keep their A ranking and stay in every overall number.
Dev = folds 0,1 ; test = folds 2,3,4 (scaffold groups, see baseline.py).

fiora_venv python -I -X utf8 analysis/siteloc/evaluate.py --tag '' [--base A]
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd

OUT = 'C:/Users/adity/Downloads/Enveda/work/siteloc'
HB = 'C:/Users/adity/Downloads/Enveda/work/hardbench'
DEV = (0, 1)


def z(v):
    v = np.asarray(v, float); s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def rr(r):
    r = np.asarray(r); return np.where(r <= 25, 1.0 / r, 0.0)


def build(base, tag, T):
    Bs = pd.read_parquet(f'{OUT}/baseline.parquet')
    Bs['S0'] = Bs[base]
    Bs = Bs.sort_values(['mid', 'S0'], ascending=[True, False])
    Bs['pos'] = Bs.groupby('mid').cumcount()
    tr = Bs[Bs.is_truth == 1].set_index('mid')
    rank0 = {m: 1 + int((Bs.loc[Bs.mid == m, 'S0'].values > tr.at[m, 'S0']).sum()) for m in []}
    g = Bs.groupby('mid')
    above = Bs.merge(tr[['S0']].rename(columns={'S0': 'ts'}), left_on='mid', right_index=True)
    rank0 = (above.S0 > above.ts).groupby(above.mid).sum() + 1
    F = pd.read_parquet(f'{OUT}/feats{tag}.parquet')
    mols = {}
    top = Bs[Bs.pos < T]
    for mid, gg in top.groupby('mid'):
        mols[mid] = dict(A=gg.S0.values, y=gg.is_truth.values, pid=gg.pid.values)
    meta = tr[['stratum', 'fold']].copy(); meta['rank0'] = rank0
    return mols, F, meta


def prep_feats(mols, F, k_max=3):
    """dict mid -> arrays (T x k) of modcos, delta, tani, mcs, site, site_S, site_U aligned to the top-T pids."""
    out = {}
    for (mid), g in F.groupby('mid'):
        if mid not in mols:
            continue
        pids = mols[mid]['pid']; T = len(pids)
        pos = {p: i for i, p in enumerate(pids)}
        arr = {c: np.full((T, k_max), np.nan) for c in ('modcos', 'delta', 'tani', 'mcs', 'site', 'site_S', 'site_U')}
        for r in g.itertuples():
            if r.pid in pos and r.prank <= k_max:
                for c in arr:
                    arr[c][pos[r.pid], r.prank - 1] = getattr(r, c, np.nan)
        out[mid] = arr
    return out


def wmean(x, s):
    ok = np.isfinite(x) & (s > 0)
    num = np.where(ok, x * s, 0).sum(1); den = np.where(ok, s, 0).sum(1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def score_mol(m, f, cfg, site=True):
    A = m['A']; zA = z(A)
    if f is None:
        return zA, False, False
    k, tau, simc, wb, scale, sitec, wc = cfg
    s = np.nan_to_num(f['modcos'][:, :k], nan=0.0)
    s = np.where(s >= tau, s, 0.0)
    if not (s > 0).any():
        return zA, False, False
    smax = s.max()
    sim = wmean(f[simc][:, :k], s)
    zs = np.nan_to_num(z(np.nan_to_num(sim, nan=np.nanmean(sim) if np.isfinite(sim).any() else 0)))
    sc = smax if scale else 1.0
    out = zA + wb * sc * zs
    has_site = False
    if site and wc != 0:
        ss = np.where(np.abs(np.nan_to_num(f['delta'][:, :k])) > 0.5, s, 0.0)
        st = wmean(f[sitec][:, :k], ss)
        if np.isfinite(st).any():
            has_site = True
            st = np.where(np.isfinite(st), st, np.nanmean(st))
            out = out + wc * sc * z(st)
    return out, True, has_site


def ranks(mols, feats, meta, cfg, site=True, mids=None):
    res = {}
    for mid in (mids if mids is not None else meta.index):
        r0 = int(meta.at[mid, 'rank0'])
        m = mols[mid]
        if r0 > len(m['A']) or not m['y'].any():
            res[mid] = (r0, False, False); continue
        sc, cov, hs = score_mol(m, feats.get(mid), cfg, site)
        t = sc[m['y'] == 1][0]
        res[mid] = (1 + int((sc > t).sum()), cov, hs)
    return res


def paired(ra, rb, n_boot=2000, seed=0):
    ra, rb = np.asarray(ra), np.asarray(rb)
    d = rr(ra) - rr(rb); t = (ra == 1).astype(float) - (rb == 1).astype(float)
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd, bt = d[idx].mean(1), t[idx].mean(1)
    return dict(n=int(len(d)), MRR_a=round(float(rr(ra).mean()), 4), MRR_b=round(float(rr(rb).mean()), 4),
                dMRR=round(float(d.mean()), 4), ci=[round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
                dtop1=round(float(t.mean()), 4), top1_ci=[round(float(np.percentile(bt, 2.5)), 4), round(float(np.percentile(bt, 97.5)), 4)],
                wins=int((ra < rb).sum()), losses=int((ra > rb).sum()),
                lost_rank1=int(((rb == 1) & (ra != 1)).sum()), gained_rank1=int(((ra == 1) & (rb != 1)).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default=''); ap.add_argument('--base', default='A')
    ap.add_argument('--T', type=int, default=20); ap.add_argument('--all_dev', action='store_true',
                                                                   help='pilot: tune and report on all molecules')
    a = ap.parse_args()
    mols, F, meta = build(a.base, a.tag, a.T)
    feats = prep_feats(mols, F)
    meta = meta[meta.index.isin(set(mols))]
    if a.tag == '_pilot' or a.all_dev:
        meta = meta[meta.index.isin(set(F.mid)) | True]
    dev = meta[meta.fold.isin(DEV)].index if not a.all_dev else meta.index
    test = meta[~meta.fold.isin(DEV)].index if not a.all_dev else meta.index
    if a.tag == '_pilot':
        pm = set(pd.read_parquet(f'{OUT}/parents_pilot.parquet').mid)
        dev = [m for m in dev if m in pm]; test = [m for m in test if m in pm]
    rep = dict(base=a.base, T=a.T, n_dev=len(dev), n_test=len(test))
    rA_dev = np.array([meta.at[m, 'rank0'] for m in dev])
    # ---- tune B
    grid = list(itertools.product((1, 2, 3), (0.3, 0.5, 0.6, 0.7, 0.8), ('tani', 'mcs'), (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5),
                                  (False, True)))
    best = None
    for k, tau, simc, wb, scale in grid:
        cfg = (k, tau, simc, wb, scale, 'site', 0.0)
        R = ranks(mols, feats, meta, cfg, site=False, mids=dev)
        mrr = rr([R[m][0] for m in dev]).mean()
        if best is None or mrr > best[0]:
            best = (mrr, cfg)
    cfgB = best[1]
    rep['B_cfg'] = dict(zip(('k', 'tau', 'sim', 'wb', 'scale'), cfgB[:5])); rep['B_dev_MRR'] = round(float(best[0]), 4)
    rep['A_dev_MRR'] = round(float(rr(rA_dev).mean()), 4)
    # ---- tune C on top of the frozen B
    bestC = None
    for sitec, wc in itertools.product(('site', 'site_S', 'site_U'), (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)):
        cfg = cfgB[:5] + (sitec, wc)
        R = ranks(mols, feats, meta, cfg, mids=dev)
        mrr = rr([R[m][0] for m in dev]).mean()
        if bestC is None or mrr > bestC[0]:
            bestC = (mrr, cfg)
    cfgC = bestC[1]
    rep['C_cfg'] = dict(site=cfgC[5], wc=cfgC[6]); rep['C_dev_MRR'] = round(float(bestC[0]), 4)
    # ---- also: C with jointly re-tuned B weight (sensitivity), same parents
    bestJ = None
    for wb, sitec, wc in itertools.product((0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5), ('site', 'site_S', 'site_U'),
                                           (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)):
        cfg = cfgB[:3] + (wb, cfgB[4], sitec, wc)
        R = ranks(mols, feats, meta, cfg, mids=dev)
        mrr = rr([R[m][0] for m in dev]).mean()
        if bestJ is None or mrr > bestJ[0] + 1e-9:
            bestJ = (mrr, cfg)
    cfgJ = bestJ[1]
    rep['Cjoint_cfg'] = dict(wb=cfgJ[3], site=cfgJ[5], wc=cfgJ[6]); rep['Cjoint_dev_MRR'] = round(float(bestJ[0]), 4)
    print('dev', json.dumps(rep), flush=True)
    # ---- report on test
    RB = ranks(mols, feats, meta, cfgB, site=False, mids=test)
    RC = ranks(mols, feats, meta, cfgC, mids=test)
    RJ = ranks(mols, feats, meta, cfgJ, mids=test)
    out = {}
    for name, sel in (('all', lambda m: True), ('np', lambda m: meta.at[m, 'stratum'] == 'np'),
                      ('tims', lambda m: meta.at[m, 'stratum'] == 'tims')):
        ms = [m for m in test if sel(m)]
        if not ms:
            continue
        rA = [meta.at[m, 'rank0'] for m in ms]; rB = [RB[m][0] for m in ms]; rC = [RC[m][0] for m in ms]
        cov = [RB[m][1] for m in ms]; hs = [RC[m][2] for m in ms]
        o = dict(n=len(ms), coverage_parent=round(float(np.mean(cov)), 3), coverage_site=round(float(np.mean(hs)), 3),
                 C_vs_B=paired(rC, rB), B_vs_A=paired(rB, rA), C_vs_A=paired(rC, rA),
                 Cjoint_vs_B=paired([RJ[m][0] for m in ms], rB))
        ix = [i for i, c in enumerate(hs) if c]
        if ix:
            sub = lambda r: [r[i] for i in ix]
            o['site_covered'] = dict(C_vs_B=paired(sub(rC), sub(rB)), B_vs_A=paired(sub(rB), sub(rA)))
        out[name] = o
        print(name, json.dumps(o), flush=True)
    rep['test'] = out
    json.dump(rep, open(f'{OUT}/report{a.tag}_{a.base}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
