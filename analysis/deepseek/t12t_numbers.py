"""T12_TAIL numbers for the report: base MRR, ceilings, duplicate-key reach, power."""
import json
from collections import Counter

import numpy as np

import t12t_bench as B


def main():
    Q = B.load('nnpop', 0.25)
    h = np.array([d['h'] for d in Q])
    base_mrr = np.array([1.0 / d['t'] if d['t'] else 0.0 for d in Q])
    print('base MRR@25 nnpop', round(float(base_mrr.mean()), 4), 'sd', round(float(base_mrr.std(ddof=1)), 4),
          'SE', round(float(base_mrr.std(ddof=1) / np.sqrt(len(Q))), 4))
    print('fit/test mean', round(float(base_mrr[h == 0].mean()), 4), round(float(base_mrr[h == 1].mean()), 4))
    print('truth-in-25', int(sum(1 for d in Q if d['t'])), 'absent', int(sum(1 for d in Q if not d['t'])))

    tail = [d for d in Q if 2 <= d['t'] <= 25]
    deep = [d for d in Q if 6 <= d['t'] <= 25]
    print('tail lists (t 2-25)', len(tail), 'deep (6-25)', len(deep))
    ceil_tail = sum(0.5 - 1.0 / d['t'] for d in tail)
    ceil_deep = sum(0.5 - 1.0 / d['t'] for d in deep)
    print('ceiling: move every 2-25 truth to rank 2: units', round(ceil_tail, 3), 'MRR', round(ceil_tail / len(Q), 4))
    print('ceiling: same, deep only (6-25 -> 2): units', round(ceil_deep, 3), 'MRR', round(ceil_deep / len(Q), 4))
    print('ceiling: move deep truth to rank 6: units', round(sum(1 / 6 - 1.0 / d['t'] for d in deep), 3))

    # duplicate metric keys inside the 25 window
    dup_lists, dup_above = 0, 0
    for d in Q:
        ks = d['keys']
        c = Counter(ks)
        dups = [k for k, v in c.items() if v > 1]
        if dups:
            dup_lists += 1
            if d['t']:
                first = {k: ks.index(k) + 1 for k in dups}
                if any(first[k] < d['t'] for k in dups):
                    dup_above += 1
    print('lists with duplicate metric keys in the 25:', dup_lists, 'with a duplicate above the truth:', dup_above)

    # candidate-count structure of the tail
    print('window sizes', dict(sorted(Counter(len(d['S']) for d in Q).items())))
    # where are the deep truths concentrated: weak vs nonweak
    print('deep weak/nonweak', Counter((d['weak'], d['has_mh']) for d in deep))
    json.dump(dict(base_mrr=float(base_mrr.mean()), sd=float(base_mrr.std(ddof=1)),
                   se=float(base_mrr.std(ddof=1) / np.sqrt(len(Q))),
                   ceil_tail=ceil_tail, ceil_deep=ceil_deep, n_tail=len(tail), n_deep=len(deep),
                   dup_lists=dup_lists, dup_above=dup_above), open(B.W / 't12t_numbers.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
