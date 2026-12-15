"""T12_TAIL: run the exact cell-41 snippets on the bench and compare with the priced arms."""
import math as _c2m

import numpy as np

import t12t_bench as B

_C2_NEURAL = ('_v10_out', '_v9_out', '_cp_out', '_v11_out')


def _c2_f(v):
    try:
        f = float(v)
        return f if _c2m.isfinite(f) else None
    except Exception:
        return None


def _c2_z(L, d):
    a = np.array([_c2_f(d.get(s)) if d else math.nan for s in L], dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return {s: math.nan for s in L}
    sd = float(np.std(a[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else math.nan) for s, o in zip(L, ok)}
    mu = float(np.mean(a[ok]))
    return {s: ((float(v) - mu) / sd if o else math.nan) for s, v, o in zip(L, a, ok)}


def _c2_tail(L, S):
    try:
        if len(L) < 7:
            return L
        Z = [_c2_z(L, S.get(n) or {}) for n in _C2_NEURAL]
        def sc(s):
            v = [z.get(s, _c2m.nan) for z in Z]
            return -9e9 if not all(_c2m.isfinite(x) for x in v) else min(v)
        return L[:5] + sorted(L[5:], key=lambda s: -sc(s))
    except Exception:
        return L


def _c2_tail2(L, S):
    try:
        if len(L) < 4:
            return L
        Z = [_c2_z(L, S.get(n) or {}) for n in _C2_NEURAL]
        if not all(_c2m.isfinite(z.get(L[1], _c2m.nan)) for z in Z):
            return L
        hits = [j for j in range(2, len(L))
                if all(_c2m.isfinite(z.get(L[j], _c2m.nan)) and z[L[j]] > z[L[1]] for z in Z)]
        if not hits:
            return L
        j = max(hits, key=lambda k: min(z[L[k]] - z[L[1]] for z in Z))
        return [L[0], L[j], L[1]] + [s for k, s in enumerate(L[2:], 2) if k != j]
    except Exception:
        return L


def truth_of(d):
    return d['keys'][d['t'] - 1] if d['t'] else None


def delta_of(d, order):
    t = truth_of(d)
    return B.perm_delta(d, order, t)[0] if t else 0.0


def main():
    Q = B.load('nnpop', 0.25)
    S = {d['qk']: {n: {s: d['raw'][m][s] for s in d['S']} for n, m in zip(_C2_NEURAL, B.MODELS)} for d in Q}
    for nm, fn in (('idea1', _c2_tail), ('idea2', _c2_tail2)):
        tot, fired = 0.0, 0
        for d in Q:
            key2s = {k: s for s, k in zip(d['S'], d['keys'])}
            L = d['S']
            o = fn(L, S[d['qk']])
            if o != L:
                fired += 1
            tot += delta_of(d, o)
        print(nm, 'units', round(tot, 6), 'lists changed', fired)
    print('expected: idea1 -0.306527 / 108, idea2 -0.037698 / 12')


if __name__ == '__main__':
    main()
