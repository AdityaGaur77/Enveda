"""Set-level chemotaxonomy test (2026-11-08). CPU only, local data only.

Q1: do the truths of a test set share LOTUS genera/families with each other more than their same-window look-alikes do?
Q2: transductive rescoring: taxon weights = sum of current candidate probabilities of the OTHER molecules (never truth
    labels), bonus(c) = log1p(sum of weights over c's taxa), new = base + beta z(bonus); iterate. MRR@25 + paired
    bootstrap CI. Controls (same bonus, no set information): weights from global LOTUS taxon sizes; weights from the
    candidate lists of a DIFFERENT random set of molecules.

Sets: panel (248 Enveda NP examples, timsTOF; base z(fp)+1.25 z(GLACIER stock/ft2 mean)), hardbench np (2342 library
NPs, mixed sources; base z(nn_ens)+0.5 z(pop)), random 400-subsets of it, and 'few-plant' subsets of it (molecules
whose truth LOTUS links to one of 6 genera; uses truth only to BUILD the simulated set, never in the rescoring).

py -3.11 -I -X utf8 analysis/cooccur/cooccur.py  -> work/cooccur/report.json + stdout
"""
import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/cooccur'
os.makedirs(OUT, exist_ok=True)
rng0 = np.random.default_rng(20261108)


def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    o = np.zeros_like(v)
    if ok.sum() < 2:
        return o
    sd = v[ok].std(ddof=1)
    if sd > 0:
        o[ok] = (v[ok] - v[ok].mean()) / sd
    return o


def rr25(s, ti):
    s = np.asarray(s, float); t = s[ti]
    r = 1 + int((s > t).sum() + (np.delete(s, ti) == t).sum())
    return 1.0 / r if r <= 25 else 0.0


def boot(d, n=4000, seed=0):
    d = np.asarray(d); r = np.random.default_rng(seed)
    b = d[r.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ---------------- LOTUS taxa ----------------
lot = pd.read_parquet(f'{ROOT}/work/organism/lotus_structure_genus.parquet')
TAX = {'genus': defaultdict(set), 'family': defaultdict(set)}
for k, f, g in zip(lot.ik14, lot.family, lot.genus):
    if isinstance(g, str): TAX['genus'][k].add(g)
    if isinstance(f, str): TAX['family'][k].add(f)
GSIZE = {lvl: Counter(t for k in T for t in T[k]) for lvl, T in TAX.items()}   # global LOTUS taxon sizes


# ---------------- data sets: list of dict(keys, ti, base) ----------------
def load_panel():
    panel = json.load(open(f'{ROOT}/work/glacier_ft_data2/panel_eval.json'))
    gl = json.load(open(f'{ROOT}/work/fiora/panel_glacier.json'))
    D = []
    for m in panel:
        cs = m['cands']; ti = [i for i, c in enumerate(cs) if c['truth']]
        if len(cs) < 2 or not ti:
            continue
        sm = [c['smiles'] for c in cs]
        g = np.nanmean(np.vstack([[gl[t].get(m['mid'], {}).get(s, np.nan) for s in sm] for t in ('stock', 'ft2')]), 0)
        base = z([c['fp'] for c in cs]) + 1.25 * z(g)
        D.append(dict(mid=m['mid'], keys=[c['key'][:14] for c in cs], ti=ti[0], base=base))
    return D


def load_hard():
    b = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard.parquet',
                        columns=['mid', 'key', 'is_truth', 'stratum', 'nn', 'nn_ctrl', 'pop'])
    b = b[b.stratum == 'np']
    D = []
    for mid, g in b.groupby('mid', sort=True):
        ti = np.flatnonzero(g.is_truth.values == 1)
        if len(g) < 2 or len(ti) != 1:
            continue
        base = z(0.5 * z(g.nn.values) + 0.5 * z(g.nn_ctrl.values)) + 0.5 * z(g['pop'].values)
        D.append(dict(mid=mid, keys=[k[:14] for k in g.key], ti=int(ti[0]), base=base))
    return D


# ---------------- Q1: truth-truth sharing vs look-alike-truth sharing ----------------
def q1(D, lvl):
    T = TAX[lvl]
    tk = [d['keys'][d['ti']] for d in D]
    cnt = Counter(t for k in tk for t in T[k])           # taxon -> number of truths it hosts
    n = len(D)

    def share(k, own):                                    # frac of OTHER truths sharing a taxon with k
        ts = T[k]
        if not ts:
            return np.nan
        # exact: count other truths j != own with T[tk[j]] & ts
        return sum(1 for j in range(n) if j != own and T[tk[j]] & ts) / (n - 1)

    tr = [share(tk[i], i) for i in range(n)]
    la = []
    for i, d in enumerate(D):
        o = np.argsort(-d['base'])                        # top-5 non-truth look-alikes by base score
        la += [share(d['keys'][j], i) for j in o if j != d['ti']][:5]
    tr = np.array(tr); la = np.array(la)
    return dict(n=n, truth_linked=float(np.isfinite(tr).mean()), lookalike_linked=float(np.isfinite(la).mean()),
                truth_share_mean_linked=float(np.nanmean(tr)), lookalike_share_mean_linked=float(np.nanmean(la)),
                truth_any_share=float(np.nanmean(tr > 0)), lookalike_any_share=float(np.nanmean(la > 0)),
                top_taxa=cnt.most_common(6))


# ---------------- Q2: transductive rescoring ----------------
def softmax(s, T=1.0):
    e = np.exp((s - s.max()) / T); return e / e.sum()


def taxon_weights(D, scores, lvl, T=1.0):
    """per-taxon total probability mass contributed by each molecule (kept per molecule for leave-one-out)."""
    tax = TAX[lvl]; W = Counter(); per = []
    for d, s in zip(D, scores):
        p = softmax(s, T); c = Counter()
        for k, pk in zip(d['keys'], p):
            for t in tax[k]:
                c[t] += pk
        per.append(c); W.update(c)
    return W, per


def bonus_from(W, keys, lvl, agg, sub=None):
    tax = TAX[lvl]; out = []; sub = sub or {}
    for k in keys:
        v = [max(W.get(t, 0.0) - sub.get(t, 0.0), 0.0) for t in tax[k]]
        out.append(np.log1p(sum(v) if agg == 'sum' else (max(v) if v else 0.0)))
    return np.array(out)


def rescore(D, lvl='genus', beta=0.5, iters=2, T=1.0, agg='sum', mode='self', other=None):
    """mode self: weights from the set's own other molecules (leave-one-out). global: LOTUS taxon sizes scaled to
    the same total mass. other: weights from the candidate lists of a different set `other`."""
    cur = [d['base'].copy() for d in D]
    for _ in range(iters if mode == 'self' else 1):
        if mode == 'self':
            W, per = taxon_weights(D, cur, lvl, T)
        elif mode == 'other':
            W, _ = taxon_weights(other, [o['base'] for o in other], lvl, T); per = None
        else:
            Wo, _ = taxon_weights(D, [d['base'] for d in D], lvl, T)
            tot = sum(Wo.values()); gs = GSIZE[lvl]; s = sum(gs.values())
            W = Counter({t: v * tot / s for t, v in gs.items()}); per = None
        new = []
        for i, d in enumerate(D):
            sub = per[i] if per is not None else None     # leave-one-out: drop molecule i's own mass
            b = bonus_from(W, d['keys'], lvl, agg, sub)
            new.append(d['base'] + beta * z(b) if b.any() else d['base'].copy())
        cur = new
    return cur


def mrr_of(D, scores):
    return np.array([rr25(s, d['ti']) for d, s in zip(D, scores)])


def evaluate(D, name, report, grid=True, other=None):
    base = mrr_of(D, [d['base'] for d in D])
    res = dict(n=len(D), base_mrr=float(base.mean()))
    cfgs = [('genus', 0.5, 2, 1.0, 'sum')]                 # pre-registered default first
    if grid:
        cfgs += [(l, b, it, T, a) for l in ('genus', 'family') for b in (0.25, 1.0) for it in (1, 3)
                 for T in (1.0,) for a in ('sum', 'max')]
    rows = []
    for (l, b, it, T, a) in cfgs:
        r = dict(lvl=l, beta=b, iters=it, agg=a)
        s = mrr_of(D, rescore(D, l, b, it, T, a, 'self'))
        r['self'] = boot(s - base); r['self_mrr'] = float(s.mean())
        g = mrr_of(D, rescore(D, l, b, it, T, a, 'global'))
        r['global_ctrl'] = boot(g - base)
        r['self_minus_global'] = boot(s - g)
        if other is not None:
            o = mrr_of(D, rescore(D, l, b, it, T, a, 'other', other))
            r['other_ctrl'] = boot(o - base); r['self_minus_other'] = boot(s - o)
        rows.append(r)
    res['configs'] = rows
    report[name] = res
    d0 = rows[0]
    print(f"[{name}] n={len(D)} base {res['base_mrr']:.4f} | default genus b0.5: self {d0['self_mrr']:.4f} "
          f"d={d0['self'][0]:+.4f} [{d0['self'][1]:+.4f},{d0['self'][2]:+.4f}] | global ctrl d={d0['global_ctrl'][0]:+.4f}"
          f" | self-global {d0['self_minus_global'][0]:+.4f} [{d0['self_minus_global'][1]:+.4f},{d0['self_minus_global'][2]:+.4f}]"
          + (f" | self-other {d0['self_minus_other'][0]:+.4f} [{d0['self_minus_other'][1]:+.4f},{d0['self_minus_other'][2]:+.4f}]"
             if other is not None else ''))
    if grid:
        best = max(rows, key=lambda r: r['self'][0])
        print(f"   best grid cfg {best['lvl']} b{best['beta']} it{best['iters']} {best['agg']}: self d={best['self'][0]:+.4f}"
              f" [{best['self'][1]:+.4f},{best['self'][2]:+.4f}] self-global {best['self_minus_global'][0]:+.4f}")
    return res


def oracle(D, lvl='genus', beta=0.5):
    """upper bound: weights from the OTHER molecules' truths (leave-one-out). Diagnostic only."""
    tax = TAX[lvl]; W = Counter(t for d in D for t in tax[d['keys'][d['ti']]])
    out = []
    for d in D:
        own = {t: 1.0 for t in tax[d['keys'][d['ti']]]}
        b = bonus_from(W, d['keys'], lvl, 'sum', own)
        out.append(d['base'] + beta * z(b) if b.any() else d['base'])
    return float(mrr_of(D, out).mean() - mrr_of(D, [d['base'] for d in D]).mean())


def main():
    report = {}
    P = load_panel(); H = load_hard()
    print('panel', len(P), 'hardbench np', len(H))
    for nm, D in (('panel', P), ('hard_np', H)):
        for lvl in ('genus', 'family'):
            r = q1(D, lvl); report[f'q1_{nm}_{lvl}'] = r
            print(f"Q1 {nm} {lvl}: linked truth {r['truth_linked']:.2f} lookalike {r['lookalike_linked']:.2f} | "
                  f"mean share of other truths (linked only) truth {r['truth_share_mean_linked']:.4f} vs lookalike "
                  f"{r['lookalike_share_mean_linked']:.4f} | any share {r['truth_any_share']:.2f} vs {r['lookalike_any_share']:.2f}"
                  f" | top {r['top_taxa'][:4]}")
        report[f'oracle_{nm}'] = {l: oracle(D, l) for l in ('genus', 'family')}
        print(f"ORACLE (truth-label weights, diagnostic) {nm}: {report[f'oracle_{nm}']}")
    evaluate(P, 'panel', report, grid=True, other=[H[i] for i in rng0.choice(len(H), 248, replace=False)])
    evaluate(H, 'hard_np_all', report, grid=True)
    # random 400-subsets (mixed sources) and few-plant subsets
    deltas_rand, deltas_few = [], []
    tk_gen = [TAX['genus'][d['keys'][d['ti']]] for d in H]
    gcount = Counter(t for s in tk_gen for t in s)
    big = [g for g, c in gcount.items() if c >= 25]
    for rep in range(10):
        r = np.random.default_rng(100 + rep)
        idx = r.choice(len(H), 400, replace=False); S = [H[i] for i in idx]
        rest = [H[i] for i in r.choice(np.setdiff1d(np.arange(len(H)), idx), 400, replace=False)]
        b = mrr_of(S, [d['base'] for d in S]); s = mrr_of(S, rescore(S)); o = mrr_of(S, rescore(S, mode='other', other=rest))
        deltas_rand.append((s.mean() - b.mean(), s.mean() - o.mean()))
        gs = set(r.choice(big, 6, replace=False))
        fi = [i for i in range(len(H)) if tk_gen[i] & gs]
        S2 = [H[i] for i in fi]
        rest2 = [H[i] for i in r.choice([i for i in range(len(H)) if i not in set(fi)], len(fi), replace=False)]
        b2 = mrr_of(S2, [d['base'] for d in S2]); s2 = mrr_of(S2, rescore(S2))
        o2 = mrr_of(S2, rescore(S2, mode='other', other=rest2))
        deltas_few.append((len(S2), s2.mean() - b2.mean(), s2.mean() - o2.mean(), b2.mean()))
    dr = np.array(deltas_rand); df = np.array(deltas_few)
    report['hard_rand400'] = dict(self_minus_base=dr[:, 0].tolist(), self_minus_other=dr[:, 1].tolist())
    report['hard_fewplant'] = dict(n=df[:, 0].tolist(), self_minus_base=df[:, 1].tolist(),
                                   self_minus_other=df[:, 2].tolist(), base=df[:, 3].tolist())
    print(f"hard random-400 x10: self-base mean {dr[:,0].mean():+.4f} (min {dr[:,0].min():+.4f} max {dr[:,0].max():+.4f}); "
          f"self-other {dr[:,1].mean():+.4f}")
    print(f"hard few-plant (6 genera, n~{df[:,0].mean():.0f}) x10: self-base mean {df[:,1].mean():+.4f} "
          f"(min {df[:,1].min():+.4f} max {df[:,1].max():+.4f}); self-other {df[:,2].mean():+.4f}")
    json.dump(report, open(f'{OUT}/report.json', 'w'), indent=1, default=str)
    print('wrote', f'{OUT}/report.json')


if __name__ == '__main__':
    main()
