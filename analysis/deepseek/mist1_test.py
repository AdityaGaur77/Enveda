"""MIST rank-1-only promotion (the reopen.md #3 idea): GO/NO-GO re-score of the saved fair rows.

Input: work/frigid/mist_rerank_fair_rows.npz (analysis/frigid/mist_rerank.py).
  hardbench molecules, all excluded from the MIST fine-tune (2,932/2,932 keys in work/mist_ft_ds/excluded_ik14.txt);
  each list is the baseline top 25; each candidate is scored by the Bernoulli log-likelihood of its own bits under the
  fingerprint MIST predicts for the CANDIDATE's own formula (the fair version, the same code path the deployed cell
  kaggle/p492-mist/cell_mist_rerank.py uses: same feat.py, same mist_ft_best.pt, same log-likelihood).
  'tims' = timsTOF holdout (581/590 spectra timsTOF; the hidden-test instrument), 'np' = other instruments.

Rule (a511-nist-mist1):
  leader = rank 1. best = argmax ll among the top-k. Promote best to rank 1 iff ll[best] - ll[leader] > margin
  (nats) or the same difference in within-list z units; ranks 2-25 keep their relative order.

Outputs: analysis/deepseek/mist1.json
  - grid per stratum / top-k / unit: promotions per 100, precision, harm, dMRR over ALL molecules + bootstrap CI,
  - held-out margin selection (2-fold / 4-fold by crc32(mid)) so the margin is not chosen in-sample,
  - the transfer check: the deployed z(-log rank) + 0.75 z(ll) blend on the same rows (its head-flip rate is what the
    2026-11-22 hidden run falsified: 372 lists reordered, 0 rank-1 changes, LB 0.481 vs 0.492).
"""
from __future__ import annotations

import json
import os
import zlib

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
NPZ = os.path.join(ROOT, 'work', 'frigid', 'mist_rerank_fair_rows.npz')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'mist1.json')

NATS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0]
ZS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
TOPS = (5, 25)
NBOOT = 2000
RNG = np.random.default_rng(20261130)


# ---------------------------------------------------------------- data
def load():
    d = np.load(NPZ, allow_pickle=True)
    strata = np.asarray(d['strata'])
    rows = []
    for i in range(len(strata)):
        A = np.asarray(d[f'A_{i}'], float)
        t = np.asarray(d[f't_{i}'], bool)
        ll = np.asarray(d[f'll_{i}'], float)
        rows.append(dict(i=i, A=A, t=t, ll=ll, s=str(strata[i])))
    return rows


def mids(rows):
    """Recover each row's molecule id by matching its A vector (the A_i arrays are the top-25 A values)."""
    import pandas as pd
    B = pd.read_parquet(f'{ROOT}/work/siteloc/baseline.parquet', columns=['mid', 'A', 'is_truth'])
    sig = {}
    for mid, g in B.sort_values(['mid', 'A'], ascending=[True, False]).groupby('mid', sort=False):
        sig[tuple(np.round(g.head(25).A.values.astype(float), 9))] = mid
    out = []
    for q in rows:
        m = sig.get(tuple(np.round(q['A'].astype(float), 9)))
        if m is None:
            raise SystemExit('unmatched A vector at row %d' % q['i'])
        out.append(m)
    return out


# ---------------------------------------------------------------- helpers
def order_of(q):
    return np.argsort(-q['A'], kind='stable')


def truth_rank(t, order):
    idx = np.flatnonzero(t[order])
    return 0 if len(idx) == 0 else int(idx[0]) + 1


def rr(rank):
    return 0.0 if rank == 0 else 1.0 / rank


def boot_ci(d, nb=NBOOT):
    n = len(d)
    bs = np.array([d[RNG.integers(0, n, n)].mean() for _ in range(nb)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def promote(q, margin, top, unit):
    order = order_of(q)
    leader = int(order[0])
    cand = [int(i) for i in order[:top] if q['ll'][i] > -1e8]
    if not cand:
        return None
    best = cand[int(np.argmax(q['ll'][cand]))]
    if best == leader:
        return None
    delta = q['ll'][best] - q['ll'][leader]
    if unit == 'z':
        ok = q['ll'] > -1e8
        sd = float(q['ll'][ok].std()) + 1e-9
        delta = delta / sd
    return best if delta > margin else None


def eval_rule(rows, margin, top, unit):
    d, prec, harm, depth, both_wrong = [], [], [], [], 0
    for q in rows:
        br = truth_rank(q['t'], order_of(q))
        best = promote(q, margin, top, unit)
        if best is None:
            d.append(0.0)
            continue
        order = order_of(q)
        new = [best] + [int(i) for i in order if int(i) != best]
        nr = truth_rank(q['t'], np.asarray(new))
        d.append(rr(nr) - rr(br))
        prec.append(bool(q['t'][best]))
        harm.append(bool(q['t'][order[0]]))
        depth.append(br)
        both_wrong += int((not q['t'][best]) and (not q['t'][order[0]]))
    d = np.asarray(d, float)
    n = len(d)
    res = dict(margin=margin, unit=unit, top=top, n=n, promotions=len(prec),
               per100=round(100 * len(prec) / n, 2) if n else 0.0,
               d_mrr=round(float(d.mean()), 5), ci=[round(x, 5) for x in boot_ci(d)],
               ci_above_zero=bool(np.percentile([d[RNG.integers(0, n, n)].mean() for _ in range(400)], 2.5) > 0))
    if prec:
        res.update(precision=round(float(np.mean(prec)), 3), harm=round(float(np.mean(harm)), 3),
                   prec_over_harm=round(float(np.mean(prec) / max(1e-9, np.mean(harm))), 2),
                   both_wrong=both_wrong,
                   base_truth_depth={int(k): int(sum(1 for x in depth if x == k)) for k in sorted(set(depth))})
    return res


def base_stats(rows):
    d = [rr(truth_rank(q['t'], order_of(q))) for q in rows]
    t1 = [bool(q['t'][order_of(q)[0]]) for q in rows]
    depth = [truth_rank(q['t'], order_of(q)) for q in rows]
    return dict(molecules=len(rows), base_mrr=round(float(np.mean(d)), 4), base_top1=round(float(np.mean(t1)), 4),
                truth_depth={int(k): int(sum(1 for x in depth if x == k)) for k in range(1, 6)})


def blend_check(rows, w):
    """The deployed 2026-11-22 rule: z(-log rank) + w z(ll). Returns the rank-1 flip rate and the dMRR split."""
    df, dt = [], []
    flips = 0
    for q in rows:
        if not (q['ll'] > -1e8).any():
            continue
        ll = np.maximum(q['ll'], q['ll'][q['ll'] > -1e8].min())
        base = order_of(q)
        sc = (lambda v: (v - v.mean()) / (v.std() + 1e-9))(-np.log(np.arange(1, len(q['A']) + 1)).astype(float)) \
            + w * (lambda v: (v - v.mean()) / (v.std() + 1e-9))(ll)
        new = base[np.argsort(-sc[base], kind='stable')]
        d = rr(truth_rank(q['t'], new)) - rr(truth_rank(q['t'], base))
        if new[0] != base[0]:
            flips += 1
            df.append(d)
        else:
            dt.append(d)
    n = len(rows)
    d = np.asarray(df + dt, float)
    return dict(w=w, n=n, top1_flips=flips, flips_per100=round(100 * flips / n, 2),
                d_mrr=round(float(d.mean()), 5),
                d_mrr_from_flips=round(float(np.sum(df) / n), 5),
                d_mrr_from_tail=round(float(np.sum(dt) / n), 5),
                d_flip_mean=round(float(np.mean(df)), 4) if df else 0.0)


# ---------------------------------------------------------------- main
def main():
    rows = load()
    mid = mids(rows)
    tims = [q for q, m in zip(rows, mid) if q['s'] == 'tims']
    npq = [q for q, m in zip(rows, mid) if q['s'] == 'np']

    out = {
        'rule': 'promote argmax ll among top-k to rank 1 iff it beats the leader by margin (nats or within-list z); '
                'ranks 2-25 keep their relative order',
        'source': 'work/frigid/mist_rerank_fair_rows.npz',
        'leak_free': 'hardbench molecules are excluded from the MIST fine-tune by InChIKey14: '
                     '2,932/2,932 bench keys are in work/mist_ft_ds/excluded_ik14.txt; the tims stratum is 581/590 timsTOF',
        'strata': {},
        'blend_transfer_check': {},
    }

    for name, sub in (('tims', tims), ('np', npq)):
        out['strata'][name] = {'base': base_stats(sub), 'grid': {}}
        for top in TOPS:
            out['strata'][name]['grid'][f'top{top}'] = {
                'nats': [eval_rule(sub, m, top, 'nats') for m in NATS],
                'z': [eval_rule(sub, m, top, 'z') for m in ZS],
            }
        out['blend_transfer_check'][name] = [blend_check(sub, w) for w in (0.5, 0.75, 1.0)]

    # held-out margin selection: pick the margin on the other folds, score the held fold
    def foldof(m, k):
        return int(zlib.crc32(m.encode()) % k)

    held = {}
    for k in (2, 4):
        fmap = {f: [q for q, m in zip(rows, mid) if q['s'] == 'tims' and foldof(m, k) == f] for f in range(k)}
        per_fold = []
        for f in range(k):
            train = [q for g in range(k) if g != f for q in fmap[g]]
            grid = [eval_rule(train, m, 5, 'nats') for m in [3, 5, 8, 10, 15, 20, 30, 50]]
            ok = [g for g in grid if g['per100'] >= 2]
            ok.sort(key=lambda g: (g['d_mrr'], g['precision'] - g['harm']), reverse=True)
            m = ok[0]['margin'] if ok else 10.0
            te = eval_rule(fmap[f], m, 5, 'nats')
            per_fold.append(dict(fold=f, margin=m, promotions=te['promotions'], per100=te['per100'],
                                 d_mrr=te['d_mrr'], ci=te['ci'], precision=te.get('precision'), harm=te.get('harm')))
        held[f'k{k}'] = per_fold
        # pooled held-out: every molecule scored by the margin chosen without it
        pooled = []
        for f in range(k):
            m = per_fold[f]['margin']
            pooled.extend([d for d in [rr(1) * 0 + 0] ])  # placeholder replaced below
        # recompute pooled dMRR by stacking per-molecule deltas
        stacked = []
        for f in range(k):
            m = per_fold[f]['margin']
            for q in fmap[f]:
                br = truth_rank(q['t'], order_of(q))
                b = promote(q, m, 5, 'nats')
                if b is None:
                    stacked.append(0.0)
                else:
                    order = order_of(q)
                    new = [b] + [int(i) for i in order if int(i) != b]
                    stacked.append(rr(truth_rank(q['t'], np.asarray(new))) - rr(br))
        st = np.asarray(stacked, float)
        held[f'k{k}_pooled'] = dict(n=len(st), d_mrr=round(float(st.mean()), 5),
                                    ci=[round(x, 5) for x in boot_ci(st)],
                                    ci_above_zero=bool(np.percentile([st[RNG.integers(0, len(st), len(st))].mean()
                                                                      for _ in range(400)], 2.5) > 0))
    out['heldout'] = held

    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)

    for name in ('tims', 'np'):
        b = out['strata'][name]['base']
        print(f'== {name}: n={b["molecules"]} base_mrr={b["base_mrr"]} base_top1={b["base_top1"]} depth={b["truth_depth"]}')
        for top in TOPS:
            for unit in ('nats', 'z'):
                for r in out['strata'][name]['grid'][f'top{top}'][unit]:
                    if not r['promotions']:
                        continue
                    mark = 'GO' if (r['per100'] >= 2 and r['ci_above_zero']) else ''
                    print(f'  top{top:<2} {unit:4} m={r["margin"]:<5} /100={r["per100"]:<6} prec={r.get("precision")} '
                          f'harm={r.get("harm")} dMRR={r["d_mrr"]:+.5f} ci=[{r["ci"][0]:+.5f},{r["ci"][1]:+.5f}] {mark}')
    for name in ('tims', 'np'):
        print(f'== blend transfer check ({name})')
        for r in out['blend_transfer_check'][name]:
            print(f'  w={r["w"]:.2f} flips/100={r["flips_per100"]:<5} dMRR={r["d_mrr"]:+.5f} '
                  f'(head {r["d_mrr_from_flips"]:+.5f} / tail {r["d_mrr_from_tail"]:+.5f}) d_flip={r["d_flip_mean"]:+.3f}')
    print('== held-out margin selection (tims)')
    for k in ('k2', 'k4'):
        print(' ', k, [(f['fold'], f['margin'], f['per100'], f['d_mrr']) for f in out['heldout'][k]])
        p = out['heldout'][k + '_pooled']
        print('  pooled', p['n'], p['d_mrr'], p['ci'], p['ci_above_zero'])
    print('wrote', OUT)


if __name__ == '__main__':
    main()
