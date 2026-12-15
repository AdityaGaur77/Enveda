"""T12_TAIL: signal power on the deep bucket (13 lists with truth at 6-25)."""
import json
from collections import Counter
import numpy as np
import t12t_bench as B

MODELS = B.MODELS


def wZ(d):
    return np.vstack([B.zw(d)[m] for m in MODELS])


def pZ(d):
    return np.vstack([d['pooolz'][m] for m in MODELS])


def main():
    Q = B.load('nnpop', 0.25)
    deep = [d for d in Q if 6 <= d['t'] <= 25]
    sigs = dict(pool_minz=lambda d: pZ(d).min(0), wz_minz=lambda d: wZ(d).min(0),
                pool_meanz=lambda d: pZ(d).mean(0), pool_maxz=lambda d: pZ(d).max(0),
                pop=lambda d: np.array([d['pop'][k] for k in d['keys']], float))
    rows = []
    for d in deep:
        truth = d['keys'][d['t'] - 1]
        row = dict(qk=d['qk'], t=d['t'], h=d['h'])
        for nm, fn in sigs.items():
            s = fn(d)
            order = [d['S'][i] for i in [0] + sorted(range(1, len(d['S'])), key=lambda i: (-s[i], i))]
            keys = [d['keys'][d['S'].index(x)] for x in order]
            row[nm] = keys.index(truth) + 1
        rows.append(row)
    for nm in sigs:
        vals = [r[nm] for r in rows]
        print(nm, 'truth rank in deep lists:', vals, '| argmax (perfect pick)', sum(1 for v in vals if v == 2),
              '| improved vs base', sum(1 for v, b in zip(vals, [r['t'] for r in rows]) if v < b),
              '| mean', round(float(np.mean(vals)), 2))
    print('base deep ranks', [r['t'] for r in rows])
    json.dump(rows, open(B.W / 't12t_deep.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
