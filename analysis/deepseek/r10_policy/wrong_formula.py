"""R10_POLICY task item 3: the wrong-leader-formula case on the R5 bench_npc composite lists.

The deep pool is built from the LEADER's formula (deep_cell _dp_job: fl = formula(leader)); when the
leader's formula != the truth's formula the truth is never in the pool -> the insert is pure loss
(present truths only displaced, absent truths unrescuable). The R5-query proxy cannot show this
(pools are same-formula-as-truth and the leader is a pool member -> rate 0 by construction), so the
rate is measured on the real-looking bench_npc composite lists (R5 proxy, guard lib_max < .825).
"""
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + os.sep + '..' + os.sep + 'r5bench')
import r5bench_base as B  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
GUARD = 0.825


def main():
    bench = B.load_bench()
    lists = json.load(open(os.path.join(HERE, '..', 'r5bench', 'lists_npc.json'), encoding='utf-8'))
    import pandas as pd
    mols = pd.read_parquet(os.path.join(HERE, '..', 'r5bench', 'mols_npc.parquet'))
    lib = {str(r.mid): float(r.lib_max) for r in mols.itertuples(index=False)}
    formula, key = B.chem()
    rows = []
    for m in bench:
        mid = str(m['mid'])
        e = lists.get(mid) or {}
        L = e.get('top25') or []
        if not L or len(L) < 2 or lib.get(mid, 0.0) >= GUARD:
            continue
        lead = e.get('leader') or L[0]
        truth = B.truth_smiles_of(m)
        if not truth or key(truth) is None or key(lead) is None:
            continue
        tk, lk = key(truth), key(lead)
        rank = next((i + 1 for i, s in enumerate(L) if key(s) == tk), None)   # tc-key identity
        wrong = formula(lead) != formula(truth)
        rows.append(dict(mid=mid, rank=rank, wrong=wrong, n=len(L)))
    R = {r['mid']: r for r in rows}

    def band(r):
        return 'r1' if r == 1 else ('2-5' if r and r <= 5 else ('6-25' if r else 'absent'))

    from collections import Counter, defaultdict
    cnt = defaultdict(lambda: [0, 0])   # band -> [n, wrong]
    for r in R.values():
        cnt[band(r['rank'])][0] += 1
        cnt[band(r['rank'])][1] += int(r['wrong'])
    n_all = len(R)
    print(f'bench guard-passing molecules with keys: {n_all}')
    rate_all = sum(v[1] for v in cnt.values()) / n_all
    print(f'wrong-leader-formula rate overall: {rate_all:.3f}')
    for b in ('r1', '2-5', '6-25', 'absent'):
        n, w = cnt[b]
        print(f'  band {b:6s}: n {n:4d}  wrong {w:4d}  rate {w / n if n else float("nan"):.3f}')
    # cost estimate under the shipped slots246 policy (k=3 accepted inserts, proxy-measured):
    # present + wrong formula -> truth displaced by 3 slots (sequential 2/4/6), evicted past 25.
    def displaced(r, slots=(2, 4, 6)):
        p = r
        for s in slots:
            if p >= s:
                p += 1
        return p
    loss_per_band = {}
    for b in ('2-5', '6-25'):
        W25 = {2: 71 / 123, 3: 34 / 123, 4: 9 / 123, 5: 9 / 123}
        pmf625 = json.load(open(os.path.join(HERE, 'results.json')))['pmf625']
        tot, mass = 0.0, 0.0
        for r in (range(2, 6) if b == '2-5' else range(6, 26)):
            pr = (W25[r] if b == '2-5' else pmf625[str(r)])
            p = displaced(r)
            loss = 1.0 / r - (1.0 / p if p <= 25 else 0.0)
            tot += pr * loss
            mass += pr
        loss_per_band[b] = tot
    print('\ncost estimate (shipped slots246, k=3 inserts, per PRESENT wrong-formula molecule):')
    for b in ('2-5', '6-25'):
        print(f'  band {b}: mean dMRR loss {loss_per_band[b]:+.4f}')
    # end-to-end cost with the measured rates and the hidden mix
    res = json.load(open(os.path.join(HERE, 'results.json')))
    resc_ip = res['point']['slots246']['resc_ip']
    w = dict(r1=.490, b25=.0846, b625=.0331, absent=.392)
    wrong_25 = cnt['2-5'][1] / cnt['2-5'][0]
    wrong_625 = cnt['6-25'][1] / cnt['6-25'][0]
    wrong_abs = cnt['absent'][1] / cnt['absent'][0]
    loss_e2e = (w['b25'] * wrong_25 * loss_per_band['2-5']
                + w['b625'] * wrong_625 * loss_per_band['6-25'])
    lost_gain = w['absent'] * wrong_abs * B_Q * resc_ip if (B_Q := res['q_board']) else 0
    print(f'\nend-to-end wrong-formula cost (mix-weighted, board reach Q={res["q_board"]}):')
    print(f'  extra present displacement loss {loss_e2e:+.5f}')
    print(f'  unreachable absent rescue        {-lost_gain:+.5f}')
    print(f'  total                            {loss_e2e - lost_gain:+.5f}')
    json.dump(dict(n=n_all, rate_all=rate_all,
                   bands={b: dict(n=cnt[b][0], wrong=cnt[b][1], rate=cnt[b][1] / cnt[b][0])
                          for b in ('r1', '2-5', '6-25', 'absent')},
                   loss_per_band=loss_per_band,
                   e2e=dict(present_loss=loss_e2e, lost_absent_gain=lost_gain,
                            total=loss_e2e - lost_gain)),
              open(os.path.join(HERE, 'wrong_formula.json'), 'w'), indent=1, default=float)
    print('\nwrote wrong_formula.json')


if __name__ == '__main__':
    main()
