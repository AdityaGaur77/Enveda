"""T12_TAIL experiment 5: incremental price AFTER the r2w swap (the state the tail cell actually sees)."""
import json
from collections import Counter

import numpy as np

import t12t_bench as B

DRAWS = 1000
MODELS = B.MODELS
BAD = {'', 'C', 'CC', 'CCC'}


def wZ(d):
    return np.vstack([B.zw(d)[m] for m in MODELS])


def poolZ(d):
    return np.vstack([d['pooolz'][m] for m in MODELS])


def votes(d):
    lead, chal = d['S'][0], d['S'][1]
    rl = [d['raw'][m].get(lead, np.nan) for m in MODELS]
    rc = [d['raw'][m].get(chal, np.nan) for m in MODELS]
    if not np.isfinite(rl + rc).all():
        return 0, 0.0, 0.0, False
    Z = wZ(d)
    v = int(sum(x > y for x, y in zip(rc, rl)))
    fused = float(sum(B.LAM[m] * (Z[k][1] - Z[k][0]) for k, m in enumerate(MODELS)))
    agreed = float(np.min(Z[:, 1] - Z[:, 0]))
    valid = bool(d['metric'][0] and d['metric'][1] and d['metric'][0] != d['metric'][1] and chal not in BAD)
    return v, fused, agreed, valid


def apply_swap(d):
    S = d['S']
    e = dict(d)
    e['S'] = [S[1], S[0]] + S[2:]
    e['keys'] = [d['keys'][1], d['keys'][0]] + d['keys'][2:]
    e['formula'] = [d['formula'][1], d['formula'][0]] + d['formula'][2:]
    e['metric'] = [d['metric'][1], d['metric'][0]] + d['metric'][2:]
    if d['t'] == 1:
        e['t'] = 2
    elif d['t'] == 2:
        e['t'] = 1
    e['swapped'] = True
    return e


def truth_of(d):
    return d['keys'][d['t'] - 1] if d['t'] else None


def delta_of(d, order):
    t = truth_of(d)
    return B.perm_delta(d, order, t)[0] if t else 0.0


def report(name, Q, orders, null, **kw):
    h = np.array([d['h'] for d in Q])
    dlt = np.array([delta_of(d, orders[d['qk']]) if orders.get(d['qk']) else 0.0 for d in Q])
    ups = sum(1 for d in Q if orders.get(d['qk']) and d['t'] and
              B.truthrank([d['keys'][d['S'].index(x)] for x in orders[d['qk']]], truth_of(d)) < d['t'])
    downs = sum(1 for d in Q if orders.get(d['qk']) and d['t'] and
                B.truthrank([d['keys'][d['S'].index(x)] for x in orders[d['qk']]], truth_of(d)) > d['t'])
    r = dict(name=name, units=round(float(dlt.sum()), 6), fit=round(float(dlt[h == 0].sum()), 6),
             test=round(float(dlt[h == 1].sum()), 6), up=ups, down=downs,
             fires=sum(1 for d in Q if orders.get(d['qk'])),
             ctrl_mean=round(float(null.mean()), 6), ctrl_p95=round(float(np.quantile(null, 0.95)), 6),
             p_ge=round(float((np.sum(null >= dlt.sum() - 1e-12) + 1) / (len(null) + 1)), 4), **kw)
    print(json.dumps(r))
    return r


def ctrl_prom(Q, orders, lo=3, draws=DRAWS, seed=41):
    rng = np.random.default_rng(seed)
    fired = [d for d in Q if orders.get(d['qk'])]
    out = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for d in fired:
            n = len(d['S'])
            j = int(rng.integers(lo - 1, n))
            o = [d['S'][0], d['S'][j]] + [s for i, s in enumerate(d['S']) if i not in (0, j)]
            tot += delta_of(d, o)
        out[k] = tot
    return out


def ctrl_sort_tail(Q, draws=DRAWS, seed=42):
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for d in Q:
            n = len(d['S'])
            if n < 3:
                continue
            s = np.zeros(n)
            s[1:] = rng.random(n - 1)
            o = [d['S'][i] for i in [0] + sorted(range(1, n), key=lambda i: (-s[i], i))]
            tot += delta_of(d, o)
        out[k] = tot
    return out


def main():
    Q = B.load('nnpop', 0.25)
    # r2w selection exactly as cell 41 / n1
    fires = []
    for d in Q:
        if len(d['S']) < 2:
            continue
        v, fused, agreed, valid = votes(d)
        d['v'], d['fused'], d['agreed'], d['valid'] = v, fused, agreed, valid
    nonweak = [d for d in Q if d['has_mh'] and not d['weak'] and len(d['S']) >= 2]
    weak = [d for d in Q if d['has_mh'] and d['weak'] and len(d['S']) >= 2]

    def sel(region, cap):
        e = [d for d in region if d['valid'] and d['v'] == 4 and d['fused'] > 0]
        e.sort(key=lambda d: (-d['fused'], -d['agreed'], d['qk']))
        return e[:cap], e

    b, be = sel(nonweak, 15)
    w, we = sel(weak, 15)
    print('r2b fires', len(b), 'eligible', len(be), '| r2w fires', len(w), 'eligible', len(we))
    moved = {d['qk'] for d in b} | {d['qk'] for d in w}
    Q2 = [apply_swap(d) if d['qk'] in moved else d for d in Q]
    base2 = np.array([1.0 / d['t'] if d['t'] else 0.0 for d in Q2])
    print('post-r2w MRR', round(float(base2.mean()), 4), 'truth-in', sum(1 for d in Q2 if d['t']),
          'deep', sum(1 for d in Q2 if 6 <= d['t'] <= 25))
    out = {}

    # --- Idea 2: all-4 consensus promotion to rank 2 on the post-swap state
    for lo in (3, 6):
        orders = {}
        for d in Q2:
            n = len(d['S'])
            if n <= lo:
                continue
            Z = wZ(d)
            hits = [j for j in range(lo - 1, n) if np.all(Z[:, j] > Z[:, 1])]
            if hits:
                j = max(hits, key=lambda j: float(np.min(Z[:, j] - Z[:, 1])))
                orders[d['qk']] = [d['S'][0], d['S'][j]] + [s for i, s in enumerate(d['S']) if i not in (0, j)]
        out['all4_%d' % lo] = report('post_all4_from_%d' % lo, Q2, orders, ctrl_prom(Q2, orders, lo=lo))

    # pooled: all-4 from rank 3 with pool z (correct normalisation)
    for lo in (3, 6):
        orders = {}
        for d in Q2:
            n = len(d['S'])
            if n <= lo:
                continue
            Z = poolZ(d)
            hits = [j for j in range(lo - 1, n) if np.all(Z[:, j] > Z[:, 1])]
            if hits:
                j = max(hits, key=lambda j: float(np.min(Z[:, j] - Z[:, 1])))
                orders[d['qk']] = [d['S'][0], d['S'][j]] + [s for i, s in enumerate(d['S']) if i not in (0, j)]
        out['all4pz_%d' % lo] = report('post_all4poolz_from_%d' % lo, Q2, orders, ctrl_prom(Q2, orders, lo=lo))

    # --- Idea 1: 6-25 sort by min z on the post-swap state
    for nm, fn in (('minz', lambda d: wZ(d).min(0)), ('pzminz', lambda d: poolZ(d).min(0)),
                   ('pop', lambda d: np.array([d['pop'][k] for k in d['keys']], float))):
        orders = {}
        for d in Q2:
            n = len(d['S'])
            if n < 7:
                continue
            s = fn(d)
            head = list(range(5))
            o = head + sorted(range(5, n), key=lambda i: (-s[i], i))
            orders[d['qk']] = [d['S'][i] for i in o]
        out['sort625_' + nm] = report('post_sort625_' + nm, Q2, orders, ctrl_sort_tail(Q2))
    json.dump(out, open(B.W / 't12t_exp5.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
