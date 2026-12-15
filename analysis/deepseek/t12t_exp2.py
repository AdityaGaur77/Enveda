"""T12_TAIL experiment 2: identity check, pool-z vs window-z consensus, promotions, bubble."""
import json
from collections import Counter

import numpy as np

import t12t_bench as B

DRAWS = 1000
MODELS = B.MODELS


def wZ(d):
    return np.vstack([B.zw(d)[m] for m in MODELS])


def pZ(d):
    return np.vstack([d['pooolz'][m] for m in MODELS])


def truth_of(d):
    return d['keys'][d['t'] - 1] if d['t'] else None


def delta_of(d, order):
    t = truth_of(d)
    return B.perm_delta(d, order, t)[0] if t else 0.0


def sort_order(d, s):
    n = len(d['S'])
    return [d['S'][i] for i in [0] + sorted(range(1, n), key=lambda i: (-s[i], i))]


def move2_order(d, j):
    S = d['S']
    return [S[0], S[j]] + [s for i, s in enumerate(S) if i not in (0, j)]


def bubble_order(d, Z, thr=0.0):
    S = list(d['S'])
    n = len(S)
    sw = []
    for i in range(1, n - 1):
        if np.all(Z[:, i + 1] - Z[:, i] > thr):
            S[i], S[i + 1] = S[i + 1], S[i]
            sw.append(i)
    return S, sw


def summary(Q, orders):
    h = np.array([d['h'] for d in Q])
    dlt = np.array([delta_of(d, orders[d['qk']]) if orders.get(d['qk']) else 0.0 for d in Q])
    return dlt, h


def ctrl_sort(Q, sigfn, draws=DRAWS, seed=11):
    rng = np.random.default_rng(seed)
    null = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for d in Q:
            n = len(d['S'])
            if n < 3:
                continue
            s = sigfn(d)
            perm = np.concatenate([[0], 1 + rng.permutation(n - 1)])
            o = [d['S'][i] for i in [0] + sorted(range(1, n), key=lambda i: (-s[perm[i]], i))]
            tot += delta_of(d, o)
        null[k] = tot
    return null


def ctrl_placement(Q, orders, draws=DRAWS, seed=12):
    """same per-list move size, random lists (n1 placement jitter) + rank jitter."""
    rng = np.random.default_rng(seed)
    fired = [(d['qk'], d['S'].index(orders[d['qk']][1]) if orders.get(d['qk']) else None) for d in Q]
    fired = [(q, r) for q, r in fired if r is not None]
    null = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for q, r in fired:
            d = next(x for x in Q if x['qk'] == q)
            n = len(d['S'])
            j = int(rng.integers(2, n))
            tot += delta_of(d, move2_order(d, j))
        null[k] = tot
    return null


def ctrl_bubble(Q, orders, nsw, draws=DRAWS, seed=13):
    rng = np.random.default_rng(seed)
    null = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for d in Q:
            m = nsw.get(d['qk'], 0)
            if not m:
                continue
            n = len(d['S'])
            S = list(d['S'])
            pos = rng.choice(np.arange(1, max(2, n - 1)), size=min(m, max(1, n - 2)), replace=False)
            for i in sorted(pos):
                S[i], S[i + 1] = S[i + 1], S[i]
            tot += delta_of(d, S)
        null[k] = tot
    return null


def report(name, Q, orders, null, **kw):
    dlt, h = summary(Q, orders)
    moved = sum(1 for d in Q if orders.get(d['qk']) and orders[d['qk']] != d['S'] and d['t'])
    ups = sum(1 for d in Q if orders.get(d['qk']) and d['t'] and B.truthrank([d['keys'][d['S'].index(s)] for s in orders[d['qk']]], truth_of(d)) < d['t'] and truth_of(d))
    downs = sum(1 for d in Q if orders.get(d['qk']) and d['t'] and B.truthrank([d['keys'][d['S'].index(s)] for s in orders[d['qk']]], truth_of(d)) > d['t'] and truth_of(d))
    r = dict(name=name, units=round(float(dlt.sum()), 6), fit=round(float(dlt[h == 0].sum()), 6),
             test=round(float(dlt[h == 1].sum()), 6), moved=moved, up=ups, down=downs,
             ctrl_mean=round(float(null.mean()), 6), ctrl_p95=round(float(np.quantile(null, 0.95)), 6),
             p_ge=round(float((np.sum(null >= dlt.sum() - 1e-12) + 1) / (len(null) + 1)), 4), **kw)
    print(json.dumps(r))
    return r


def main():
    Q = B.load('nnpop', 0.25)
    out = []
    idn = {d['qk']: sort_order(d, d['base']) for d in Q}
    order, = (idn,)
    r = report('identity_stored_base', Q, idn, np.zeros(DRAWS))
    out.append(r)
    print('lists reordered by identity sort:', sum(1 for d in Q if idn[d['qk']] != d['S']))

    sigs = dict(wz_minz=lambda d: wZ(d).min(0), wz_meanz=lambda d: wZ(d).mean(0),
                wz_maxz=lambda d: wZ(d).max(0), pz_minz=lambda d: pZ(d).min(0),
                pz_meanz=lambda d: pZ(d).mean(0), pz_maxz=lambda d: pZ(d).max(0),
                pop=lambda d: np.array([d['pop'][k] for k in d['keys']], float))
    for name, fn in sigs.items():
        orders = {d['qk']: sort_order(d, fn(d)) if len(d['S']) > 2 else None for d in Q}
        out.append(report('sort_' + name, Q, orders, ctrl_sort(Q, fn)))

    for thr in (0.0, 0.25, 0.5):
        orders, nsw = {}, {}
        for d in Q:
            o, s = bubble_order(d, wZ(d), thr)
            orders[d['qk']] = o if s else None
            nsw[d['qk']] = len(s)
        out.append(report('bubble_wz_%s' % thr, Q, orders, ctrl_bubble(Q, orders, nsw),
                          nswap=sum(nsw.values()), nlists=sum(1 for v in nsw.values() if v)))

    for name, fn in (('prom_wz_minz', lambda d: wZ(d).min(0)), ('prom_wz_mean', lambda d: wZ(d).mean(0)),
                     ('prom_pz_minz', lambda d: pZ(d).min(0)),
                     ('prom_pop', lambda d: np.array([d['pop'][k] for k in d['keys']], float))):
        orders, fired = {}, []
        for d in Q:
            n = len(d['S'])
            if n < 3:
                continue
            s = fn(d)
            j = 1 + int(np.argmax(s[1:]))
            if s[j] > s[1]:
                orders[d['qk']] = move2_order(d, j)
                fired.append((d['qk'], j + 1))
        out.append(report(name, Q, orders, ctrl_placement(Q, orders), fires=len(fired),
                          ranks=dict(Counter(r for _, r in fired))))

    z = 0
    for d in Q:
        Z = wZ(d)
        n = len(d['S'])
        if n < 3:
            continue
        if any(np.all(Z[:, j] > Z[:, 1]) for j in range(2, n)):
            z += 1
    print('all-4-above-rank2 fires (window z):', z)
    z2 = 0
    for d in Q:
        Z = pZ(d)
        n = len(d['S'])
        if n < 3:
            continue
        if any(np.all(Z[:, j] > Z[:, 1]) for j in range(2, n)):
            z2 += 1
    print('all-4-above-rank2 fires (pool z):', z2)
    json.dump(dict(results=out, structural=dict(wz=z, pz=z2)), open(B.W / 't12t_exp2.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
