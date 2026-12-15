"""T12_TAIL experiment 1: tail aggregations, r5 clean, nnpop base, signal-shuffle control."""
import json
import sys
from collections import Counter

import numpy as np

import t12t_bench as B

DRAWS = 1000


def sig(d, name):
    Z = B.zw(d)
    S = d['S']
    n = len(S)
    if name == 'minz':
        return np.min(np.vstack([Z[m] for m in B.MODELS]), axis=0)
    if name == 'meanz':
        return np.mean(np.vstack([Z[m] for m in B.MODELS]), axis=0)
    if name == 'medz':
        return np.median(np.vstack([Z[m] for m in B.MODELS]), axis=0)
    if name == 'maxz':
        return np.max(np.vstack([Z[m] for m in B.MODELS]), axis=0)
    if name == 'san':
        v = np.array([d['san'][s] for s in S], float)
        m, s = np.nanmean(v), np.nanstd(v)
        return (v - m) / s if s > 0 else np.zeros(n)
    if name == 'pop':
        v = np.array([d['pop'][k] for k in d['keys']], float)
        m, s = np.nanmean(v), np.nanstd(v)
        return (v - m) / s if s > 0 else np.zeros(n)
    if name == 'v10':
        return Z['v10']
    if name == 'nnbase':
        # the order itself: fused neural z sum (0.48/.22/.16/.14)
        return sum(B.LAM[m] * Z[m] for m in B.MODELS)
    raise ValueError(name)


def order_by(d, s, slot=None):
    S = d['S']
    n = len(S)
    tail = list(range(1, n))
    if slot is not None:
        s = s.copy()
        s[1:] = s[slot[1:]]
    o = [0] + sorted(tail, key=lambda i: (-s[i], i))
    return [S[i] for i in o]


def price(name, Q, fn, control='shuffle', draws=DRAWS, seed=7):
    rng = np.random.default_rng(seed)
    truth = {q['qk']: q['keys'][q['t'] - 1] if q['t'] else None for q in Q}
    deltas, t0s, t1s = [], [], []
    for d in Q:
        order = fn(d)
        if order is None:
            deltas.append(0.0); t0s.append(d['t']); t1s.append(d['t']); continue
        de, t0, t1 = B.perm_delta(d, order, truth[d['qk']]) if truth[d['qk']] else (0.0, d['t'], d['t'])
        deltas.append(de); t0s.append(t0); t1s.append(t1)
    deltas = np.array(deltas)
    h = np.array([d['h'] for d in Q])
    null = []
    for _ in range(draws):
        tot = 0.0
        for d in Q:
            if truth[d['qk']] is None or len(d['S']) < 3:
                continue
            n = len(d['S'])
            perm = np.concatenate([[0], 1 + rng.permutation(n - 1)])  # slot -> position
            s = sig(d, name)
            o = [0] + sorted(range(1, n), key=lambda i: (-s[perm[i]], i))
            order = [d['S'][i] for i in o]
            tot += B.perm_delta(d, order, truth[d['qk']])[0]
        null.append(tot)
    null = np.asarray(null)
    moved = [(t0, t1) for t0, t1 in zip(t0s, t1s) if t0 and t1 and t0 != t1]
    return dict(name=name, units=round(float(deltas.sum()), 6),
                fit=round(float(deltas[h == 0].sum()), 6), test=round(float(deltas[h == 1].sum()), 6),
                up=sum(1 for a, b in zip(t0s, t1s) if a and b and b < a),
                down=sum(1 for a, b in zip(t0s, t1s) if a and b and b > a),
                moved=len(moved),
                ctrl_mean=round(float(null.mean()), 6), ctrl_p95=round(float(np.quantile(null, 0.95)), 6),
                p_ge=round(float((np.sum(null >= deltas.sum() - 1e-12) + 1) / (draws + 1)), 4))


def main():
    Q = B.load('nnpop', 0.25)
    print('lists', len(Q), 'truth ranks', dict(sorted(Counter(d['t'] for d in Q).items())))
    print('halves', Counter(d['h'] for d in Q), 'nonweak_mh', sum(d['has_mh'] and not d['weak'] for d in Q),
          'weak_mh', sum(d['has_mh'] and d['weak'] for d in Q))
    deep = [d for d in Q if 6 <= d['t'] <= 25]
    print('truths at 6-25:', len(deep), 'at 2-5:', sum(1 for d in Q if 2 <= d['t'] <= 5))
    res = []
    for name in ('nnbase', 'minz', 'meanz', 'medz', 'maxz', 'san', 'pop', 'v10'):
        r = price(name, Q, lambda d, nm=name: order_by(d, sig(d, nm)))
        res.append(r)
        print(json.dumps(r))
    # where does the truth land under each aggregation, on the deep lists?
    truth = {q['qk']: q['keys'][q['t'] - 1] if q['t'] else None for q in Q}
    tab = []
    for d in deep:
        row = dict(qk=d['qk'], t=d['t'], h=d['h'])
        for nm in ('minz', 'meanz', 'maxz'):
            o = order_by(d, sig(d, nm))
            k2 = [d['keys'][d['S'].index(s)] for s in o]
            row[nm] = B.truthrank(k2, truth[d['qk']])
        tab.append(row)
    print('deep truth rank under aggregation:')
    for nm in ('minz', 'meanz', 'maxz'):
        print(nm, [r[nm] for r in tab])
    json.dump(dict(results=res, deep=tab), open(B.W / 't12t_exp1.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
