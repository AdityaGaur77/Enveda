"""T12_TAIL experiment 3: region-restricted tail reorder (ranks 6-25), r5 clean, nnpop base."""
import json
from collections import Counter

import numpy as np

import t12t_bench as B

DRAWS = 1000
MODELS = B.MODELS
LO, HI = 6, 25


def wZ(d):
    return np.vstack([B.zw(d)[m] for m in MODELS])


def pZ(d):
    return np.vstack([d['pooolz'][m] for m in MODELS])


def truth_of(d):
    return d['keys'][d['t'] - 1] if d['t'] else None


def delta_of(d, order):
    t = truth_of(d)
    return B.perm_delta(d, order, t)[0] if t else 0.0


def sort_region(d, s, lo=LO, hi=HI):
    """keep 1..lo-1 (by list position) fixed, sort positions lo-1..hi-1 by s."""
    S = d['S']
    n = len(S)
    head = list(range(0, min(lo - 1, n)))
    tail = list(range(min(lo - 1, n), min(hi, n)))
    o = head + sorted(tail, key=lambda i: (-s[i], i))
    return [S[i] for i in o]


def promote_region(d, s, lo=LO, hi=HI, target=None):
    """move the argmax of s in positions lo-1..hi-1 to position lo-1, shift others down."""
    S = d['S']
    n = len(S)
    lo0, hi0 = min(lo - 1, n), min(hi, n)
    if hi0 - lo0 < 2:
        return None
    j = lo0 + int(np.argmax(s[lo0:hi0]))
    if j == lo0:
        return None
    o = list(range(0, lo0)) + [j] + [i for i in range(lo0, n) if i != j]
    return [S[i] for i in o]


def ctrl_shuffle_region(Q, sigfn, draws=DRAWS, seed=21):
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for d in Q:
            n = len(d['S'])
            if n < LO:
                continue
            s = sigfn(d)
            lo0, hi0 = LO - 1, min(HI, n)
            perm = np.arange(n)
            perm[lo0:hi0] = rng.permutation(perm[lo0:hi0])
            o = sort_region(d, s[perm])
            tot += delta_of(d, o)
        out[k] = tot
    return out


def ctrl_region_rank(Q, orders, draws=DRAWS, seed=22, lo=LO):
    """placement jitter: same lists, same move form, random challenger rank inside the region."""
    rng = np.random.default_rng(seed)
    fired = [d for d in Q if orders.get(d['qk'])]
    out = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for d in fired:
            n = len(d['S'])
            s = np.zeros(n)
            s[lo - 1:min(HI, n)] = rng.random(min(HI, n) - (lo - 1))
            o = promote_region(d, s, lo=lo)
            if o is not None:
                tot += delta_of(d, o)
        out[k] = tot
    return out


def report(name, Q, orders, null, **kw):
    h = np.array([d['h'] for d in Q])
    dlt = np.array([delta_of(d, orders[d['qk']]) if orders.get(d['qk']) else 0.0 for d in Q])
    ups = downs = 0
    for d in Q:
        o = orders.get(d['qk'])
        if not o or not d['t']:
            continue
        t1 = B.truthrank([d['keys'][d['S'].index(x)] for x in o], truth_of(d))
        ups += t1 < d['t']
        downs += t1 > d['t']
    r = dict(name=name, units=round(float(dlt.sum()), 6), fit=round(float(dlt[h == 0].sum()), 6),
             test=round(float(dlt[h == 1].sum()), 6), up=ups, down=downs,
             fires=sum(1 for d in Q if orders.get(d['qk'])),
             ctrl_mean=round(float(null.mean()), 6), ctrl_p95=round(float(np.quantile(null, 0.95)), 6),
             p_ge=round(float((np.sum(null >= dlt.sum() - 1e-12) + 1) / (len(null) + 1)), 4), **kw)
    print(json.dumps(r))
    return r


def main():
    Q = B.load('nnpop', 0.25)
    deep = [d for d in Q if 6 <= d['t'] <= 25]
    print('deep lists', len(deep), 'ranks', sorted(d['t'] for d in deep))
    out = []
    sigs = dict(wz_minz=lambda d: wZ(d).min(0), wz_mean=lambda d: wZ(d).mean(0),
                pz_minz=lambda d: pZ(d).min(0), pz_mean=lambda d: pZ(d).mean(0),
                pop=lambda d: np.array([d['pop'][k] for k in d['keys']], float),
                wz_std=lambda d: -wZ(d).std(0))
    for name, fn in sigs.items():
        orders = {d['qk']: sort_region(d, fn(d)) for d in Q if len(d['S']) >= LO}
        out.append(report('sort625_' + name, Q, orders, ctrl_shuffle_region(Q, fn)))
        orders2 = {d['qk']: promote_region(d, fn(d)) for d in Q if len(d['S']) >= LO}
        out.append(report('prom625_' + name, Q, orders2, ctrl_region_rank(Q, orders2)))

    # all-4 consensus promotion (parameter-free), region 3..25 and 6..25
    for lo in (3, 6):
        orders = {}
        for d in Q:
            n = len(d['S'])
            if n <= lo:
                continue
            Z = wZ(d)
            hits = [j for j in range(lo - 1, n) if np.all(Z[:, j] > Z[:, 1])]
            if hits:
                j = max(hits, key=lambda j: float(np.min(Z[:, j] - Z[:, 1])))
                orders[d['qk']] = [d['S'][0], d['S'][j]] + [s for i, s in enumerate(d['S']) if i not in (0, j)]
        out.append(report('all4_over_rank2_from_%d' % lo, Q, orders, ctrl_region_rank(Q, orders, lo=lo)))
    json.dump(out, open(B.W / 't12t_exp3.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
