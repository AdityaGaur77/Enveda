"""T12_TAIL experiment 4: base sensitivity (pop weight) + san-base trap + ICE/GL window reach."""
import json
from collections import Counter

import numpy as np

import t12t_bench as B

DRAWS = 400
MODELS = B.MODELS


def wZ(d):
    return np.vstack([B.zw(d)[m] for m in MODELS])


def truth_of(d):
    return d['keys'][d['t'] - 1] if d['t'] else None


def delta_of(d, order):
    t = truth_of(d)
    return B.perm_delta(d, order, t)[0] if t else 0.0


def sort_tail(d, s):
    n = len(d['S'])
    return [d['S'][i] for i in [0] + sorted(range(1, n), key=lambda i: (-s[i], i))]


def report(name, Q, orders, seed=31):
    h = np.array([d['h'] for d in Q])
    dlt = np.array([delta_of(d, orders[d['qk']]) if orders.get(d['qk']) else 0.0 for d in Q])
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(DRAWS):
        tot = 0.0
        for d in Q:
            n = len(d['S'])
            if n < 3:
                continue
            s = np.zeros(n)
            s[1:] = rng.random(n - 1)
            tot += delta_of(d, sort_tail(d, s))
        null.append(tot)
    null = np.array(null)
    ups = sum(1 for d in Q if orders.get(d['qk']) and d['t'] and
              B.truthrank([d['keys'][d['S'].index(x)] for x in orders[d['qk']]], truth_of(d)) < d['t'])
    downs = sum(1 for d in Q if orders.get(d['qk']) and d['t'] and
                B.truthrank([d['keys'][d['S'].index(x)] for x in orders[d['qk']]], truth_of(d)) > d['t'])
    r = dict(name=name, units=round(float(dlt.sum()), 6), fit=round(float(dlt[h == 0].sum()), 6),
             test=round(float(dlt[h == 1].sum()), 6), up=ups, down=downs,
             rand_mean=round(float(null.mean()), 6), rand_p95=round(float(np.quantile(null, 0.95)), 6))
    print(json.dumps(r))
    return r


def main():
    out = {}
    for lam in (0.0, 0.25, 0.40):
        Q = B.load('nnpop', lam)
        ranks = Counter(d['t'] for d in Q)
        tin = sum(1 for d in Q if d['t'])
        z12 = sum(1 for d in Q if len(d['S']) > 3 and any(np.all(wZ(d)[:, j] > wZ(d)[:, 1]) for j in range(2, len(d['S']))))
        base = np.mean([1.0 / d['t'] if d['t'] else 0.0 for d in Q])
        print('==== lam', lam, 'truth-in', tin, 'deep', sum(1 for d in Q if 6 <= d['t'] <= 25), 'base MRR', round(base, 4), 'all4 fires', z12)
        out[lam] = dict(tin=tin, base=base, all4=z12)
        for nm in ('minz', 'meanz'):
            orders = {d['qk']: sort_tail(d, wZ(d).min(0) if nm == 'minz' else wZ(d).mean(0)) for d in Q if len(d['S']) > 2}
            out[lam][nm] = report('lam%s_sort_%s' % (lam, nm), Q, orders)
        # all-4 promotion from rank 3
        orders = {}
        for d in Q:
            n = len(d['S'])
            if n <= 3:
                continue
            Z = wZ(d)
            hits = [j for j in range(2, n) if np.all(Z[:, j] > Z[:, 1])]
            if hits:
                j = max(hits, key=lambda j: float(np.min(Z[:, j] - Z[:, 1])))
                orders[d['qk']] = [d['S'][0], d['S'][j]] + [s for i, s in enumerate(d['S']) if i not in (0, j)]
        out[lam]['all4prom'] = report('lam%s_all4prom' % lam, Q, orders)

    # san-base context check (n1 primary order): how much does a tail re-sort "gain" on a weak leader?
    Qs = B.load('san', 0.25)
    print('==== san base truth ranks', dict(sorted(Counter(d['t'] for d in Qs).items())))
    for nm in ('minz',):
        orders = {d['qk']: sort_tail(d, wZ(d).min(0)) for d in Qs if len(d['S']) > 2}
        out['san_base'] = report('san_sort_minz', Qs, orders)
    json.dump(out, open(B.W / 't12t_exp4.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
