"""R10_POLICY item 3b: wrong-leader-formula rate on a REAL pipeline list set — the v69-fair judge's
own shipped lists (judge_meta.parquet, sub_rank; not same-formula-constrained). bench_npc cannot
measure this (its candidate sets are same-formula by construction, measured 0/1001)."""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + os.sep + '..' + os.sep + 'r5bench')
import r5bench_base as B  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')


def main():
    meta = pd.read_parquet(os.path.join(HERE, '..', 'r5bench', 'judge_meta.parquet'))
    formula, key = B.chem()
    res = []
    for mid, g in meta.groupby('mid'):
        g = g.sort_values('sub_rank')
        smis = [str(s) for s in g.smiles]
        if len(smis) < 2:
            continue
        lead = smis[0]
        tset = set(g.loc[g.is_truth == 1, 'smiles'].astype(str))
        if not tset or key(lead) is None:
            continue
        truth = next(iter(tset))
        if key(truth) is None:
            continue
        rank = next((i + 1 for i, s in enumerate(smis) if key(s) == key(truth)), None)
        res.append(dict(mid=str(mid), rank=rank, wrong=bool(formula(lead) != formula(truth))))
    from collections import defaultdict
    cnt = defaultdict(lambda: [0, 0])
    for r in res:
        b = 'r1' if r['rank'] == 1 else ('2-5' if r['rank'] and r['rank'] <= 5 else ('6-25' if r['rank'] else 'absent'))
        cnt[b][0] += 1
        cnt[b][1] += int(r['wrong'])
    n = len(res)
    print(f'judge molecules with leader+truth keys: {n}')
    print(f"wrong-leader-formula rate overall: {sum(v[1] for v in cnt.values()) / n:.3f}")
    for b in ('r1', '2-5', '6-25', 'absent'):
        nn, w = cnt[b]
        print(f'  band {b:6s}: n {nn:4d}  wrong {w:4d}  rate {w / nn if nn else float("nan"):.3f}')
    json.dump(dict(n=n, rate_all=sum(v[1] for v in cnt.values()) / n,
                   bands={b: dict(n=cnt[b][0], wrong=cnt[b][1], rate=(cnt[b][1] / cnt[b][0]) if cnt[b][0] else None)
                          for b in ('r1', '2-5', '6-25', 'absent')}),
              open(os.path.join(HERE, 'wrong_formula_judge.json'), 'w'), indent=1, default=float)
    print('wrote wrong_formula_judge.json')


if __name__ == '__main__':
    main()
