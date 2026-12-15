"""Diagnostics for the MIST rank-1-only GO/NO-GO (mist1).

(1) Reproduce the deployed p492-mist blend z(-log rank) + 0.75 z(ll) on the same rows and split its dMRR into
    molecules that flipped rank 1 and molecules that did not. This is the transfer check: the real 11-22 run had
    372/400 lists reordered and 0 top-1 changes and scored -0.011.
(2) Held-out margin selection for the promotion rule (2-fold and 4-fold by mid hash): choose the margin on the
    other folds, score on the held fold -> removes the in-sample margin selection.
(3) Where the promotion gains come from (truth depth of the promoted molecule).
"""
from __future__ import annotations

import hashlib
import json
import os
import zlib

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
NPZ = os.path.join(ROOT, 'work', 'frigid', 'mist_rerank_fair_rows.npz')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'mist1_diag.json')
NBOOT = 3000


def load():
    d = np.load(NPZ, allow_pickle=True)
    strata = np.asarray(d['strata'])
    keys = set(d.keys())
    rows = []
    # mid is not stored in the npz; recompute the molecule order the same way mist_rerank.py builds it
    for i in range(len(strata)):
        A = np.asarray(d[f'A_{i}'], float)
        t = np.asarray(d[f't_{i}'], bool)
        ll = np.asarray(d[f'll_{i}'], float)
        rows.append(dict(i=i, A=A, t=t, ll=ll, s=str(strata[i])))
    return rows


def mid_order(rows):
    """Recover the mid of every saved row by matching its A vector (the A_i arrays are the top-25 A values)."""
    import pandas as pd
    B = pd.read_parquet(f'{ROOT}/work/siteloc/baseline.parquet', columns=['mid', 'A', 'is_truth'])
    sig = {}
    for mid, g in B.sort_values(['mid', 'A'], ascending=[True, False]).groupby('mid', sort=False):
        g = g.head(25)
        sig[tuple(np.round(g.A.values.astype(float), 9))] = mid
    out = []
    for q in rows:
        key = tuple(np.round(q['A'].astype(float), 9))
        m = sig.get(key)
        if m is None:
            raise SystemExit('unmatched A vector at row %d' % q['i'])
        out.append(m)
    return out


def z(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def order_of(q):
    return np.argsort(-q['A'], kind='stable')


def rr_from(t, order):
    idx = np.flatnonzero(t[order])
    return 0.0 if len(idx) == 0 else 1.0 / (int(idx[0]) + 1)


def clip_ll(ll):
    ok = ll > -1e8
    if not ok.any():
        return None
    m = ll[ok].min()
    return np.maximum(ll, m)


def blend_stats(rows, w):
    """z(-log rank) + w z(ll), as the deployed cell does it."""
    flips, d_flip, d_tail, n_flip, n_tail = [], [], [], 0, 0
    for q in rows:
        c = clip_ll(q['ll'])
        if c is None:
            continue
        base = order_of(q)
        sc = z(-np.log(np.arange(1, len(q['A']) + 1)).astype(float)) + w * z(c)
        new = base[np.argsort(-sc[base], kind='stable')]
        rb, rn = rr_from(q['t'], base), rr_from(q['t'], new)
        d = rn - rb
        if new[0] != base[0]:
            n_flip += 1
            d_flip.append(d)
        else:
            n_tail += 1
            d_tail.append(d)
    return dict(w=w, molecules=n_flip + n_tail, top1_flips=n_flip,
                flips_per100=round(100 * n_flip / max(1, n_flip + n_tail), 2),
                d_mrr_flip=round(float(np.mean(d_flip)), 5) if d_flip else 0.0,
                d_mrr_noflip=round(float(np.mean(d_tail)), 5) if d_tail else 0.0,
                d_mrr_total=round(float(np.mean(d_flip + d_tail)), 5),
                flip_share=round(100 * float(np.sum(d_flip)) / max(1e-9, float(np.sum(d_flip) + np.sum(d_tail))), 1))


def promote(q, margin, top=5, kind='nats'):
    order = order_of(q)
    leader = int(order[0])
    cand = [int(i) for i in order[:top] if q['ll'][i] > -1e8]
    if not cand:
        return None
    ll = q['ll'][cand]
    best = cand[int(np.argmax(ll))]
    if best == leader:
        return None
    if kind == 'nats':
        delta = q['ll'][best] - q['ll'][leader]
    else:
        c = clip_ll(q['ll'])
        delta = (q['ll'][best] - q['ll'][leader]) / (c.std() + 1e-9)
    if delta <= margin:
        return None
    return best


def d_of(q, best):
    base = order_of(q)
    rb = rr_from(q['t'], base)
    new = [best] + [int(i) for i in base if int(i) != best]
    return rr_from(q['t'], new) - rb, bool(q['t'][best]), bool(q['t'][base[0]])


def grid(rows, margins, top, kind):
    out = []
    for m in margins:
        ds, prec, harm, depths = [], [], [], []
        for q in rows:
            b = promote(q, m, top, kind)
            if b is None:
                continue
            d, p, h = d_of(q, b)
            ds.append(d); prec.append(p); harm.append(h)
            depth = int(np.flatnonzero(q['t'][order_of(q)])[0]) + 1
            depths.append(depth)
        if not ds:
            out.append(dict(margin=m, n=0, per100=0.0))
            continue
        out.append(dict(margin=m, promotions=len(ds), per100=round(100 * len(ds) / len(rows), 2),
                        precision=round(float(np.mean(prec)), 3), harm=round(float(np.mean(harm)), 3),
                        d_mrr=round(float(np.mean(ds)), 5),
                        promoted_depth={int(k): int(sum(1 for x in depths if x == k)) for k in sorted(set(depths))}))
    return out


def main():
    rows = load()
    mids = mid_order(rows)
    tims = [q for q, m in zip(rows, mids) if q['s'] == 'tims']
    npq = [q for q, m in zip(rows, mids) if q['s'] == 'np']
    res = {'blend_transfer_check': {}, 'heldout_margin': {}, 'promoted_depth': {}, 'molecules': {}}

    # (1) transfer check against the 11-22 run (0 top-1 changes, -0.011 LB)
    for name, sub in (('tims', tims), ('np', npq)):
        res['blend_transfer_check'][name] = [blend_stats(sub, w) for w in (0.5, 0.75, 1.0, 1.5)]
        res['molecules'][name] = len(sub)

    # (2) held-out margin selection, folds by crc32(mid)
    def fold(mid, k):
        return int(zlib.crc32(mid.encode()) % k)

    for k in (2, 4):
        folds = {f: [(q, m) for q, m in zip(rows, mids) if fold(m, k) == f] for f in range(k)}
        for label, subset in (('tims', [0, 1]), ('all', None)):
            pass
        # tims only
        fmap = {f: [q for q, m in folds[f] if q['s'] == 'tims'] for f in range(k)}
        held = []
        chosen = []
        for f in range(k):
            train = [q for g in range(k) if g != f for q in fmap[g]]
            test = fmap[f]
            cand = []
            for m in [3, 5, 8, 10, 15, 20, 30, 50]:
                tr = grid(train, [m], 5, 'nats')[0]
                if tr.get('per100', 0) >= 2:
                    cand.append((tr['d_mrr'], tr['precision'] - tr['harm'], m))
            cand.sort(reverse=True)
            m = cand[0][2] if cand else 10
            te = grid(test, [m], 5, 'nats')[0]
            chosen.append(m)
            held.append(dict(fold=f, margin=m, n=te.get('promotions', 0), per100=te.get('per100'), d_mrr=te['d_mrr'],
                             precision=te.get('precision'), harm=te.get('harm')))
        res['heldout_margin'][f'k{k}'] = dict(chosen_margins=chosen, folds=held)

    # (3) promoted-truth depth at the two deploy margins
    for m in (10.0, 20.0, 50.0):
        res['promoted_depth'][str(m)] = grid(tims, [m], 5, 'nats')[0]
    res['promoted_depth_top25'] = {str(m): grid(tims, [m], 25, 'nats')[0] for m in (10.0, 20.0)}

    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)

    print('== blend transfer check (tims)')
    for r in res['blend_transfer_check']['tims']:
        print('  w=%.2f flips/100=%5.2f d_flip=%+.4f d_noflip=%+.4f total=%+.4f  head_share=%4.1f%%'
              % (r['w'], r['flips_per100'], r['d_mrr_flip'], r['d_mrr_noflip'], r['d_mrr_total'], r['flip_share']))
    print('== blend transfer check (np)')
    for r in res['blend_transfer_check']['np']:
        print('  w=%.2f flips/100=%5.2f d_flip=%+.4f d_noflip=%+.4f total=%+.4f  head_share=%4.1f%%'
              % (r['w'], r['flips_per100'], r['d_mrr_flip'], r['d_mrr_noflip'], r['d_mrr_total'], r['flip_share']))
    print('== held-out margin selection (tims)')
    for k in ('k2', 'k4'):
        print(' ', k, 'chosen', res['heldout_margin'][k]['chosen_margins'])
        for f in res['heldout_margin'][k]['folds']:
            print('    fold %d m=%-4g n=%-3d per100=%-6s d=%+.5f prec=%s harm=%s'
                  % (f['fold'], f['margin'], f['n'], f['per100'], f['d_mrr'], f['precision'], f['harm']))
    print('== promoted truth depth (tims)')
    for m, r in res['promoted_depth'].items():
        print('  m=%-4s n=%-3d per100=%-6s d=%+.5f prec=%s harm=%s depth=%s'
              % (m, r['promotions'], r['per100'], r['d_mrr'], r['precision'], r['harm'], r['promoted_depth']))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
