"""R14_NPX: decompose the NPX rank-1 rule into leader-demotion vs alternative-promotion,
and bracket the membership artifact (truth in_table forced True / False).

Writes work/r14n_npx_decomp.json and prints a table.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import r14n_npx_price as P

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'analysis/deepseek/work'


def rr(r):
    return 1.0 / r if r > 0 else 0.0


def arm(data, mode, lead, altmin, depth, drop):
    """mode: full | demote_only | promote_only. Returns delta array + counts."""
    d = np.zeros(len(data))
    fires = fixes = breaks = lead_is_truth = alt_is_truth = 0
    for k, r in enumerate(data):
        n, t, p, tab = r['n'], r['t'], r['p'], r['tab']
        order = list(range(n))
        old = (t + 1) if t is not None else 0
        new_order = None
        if n >= 2:
            p0 = p[0]
            low_lead = p0 is not None and p0 < lead and (drop or not tab[0])
            alt = [i for i in range(1, min(depth, n)) if tab[i] and p[i] is not None and p[i] > altmin]
            if mode == 'full' and low_lead and alt:
                j = alt[0]
                new_order = [order[j], order[0]] + [i for i in range(1, n) if i != j]
                lead_is_truth += int(t == 0)
            elif mode == 'demote_only' and low_lead:
                new_order = [order[1], order[0]] + order[2:]
                lead_is_truth += int(t == 0)
            elif mode == 'promote_only' and alt:
                j = alt[0]
                new_order = [order[j], order[0]] + [i for i in range(1, n) if i != j]
                alt_is_truth += int(t == j)
        if new_order is None:
            continue
        fires += 1
        new = new_order.index(t) + 1 if t is not None else 0
        d[k] = rr(new) - rr(old)
        if old == 1 and new != 1:
            breaks += 1
        if new == 1 and old != 1:
            fixes += 1
    return d, dict(fires=fires, fixes=fixes, breaks=breaks,
                   lead_is_truth=lead_is_truth, alt_is_truth=alt_is_truth)


def with_coverage(data, mode):
    out = []
    for r in data:
        tab = list(r['tab'])
        if mode == 'truth_in' and r['t'] is not None:
            tab[r['t']] = True
        elif mode == 'truth_out' and r['t'] is not None:
            tab[r['t']] = False
        out.append(dict(r, tab=tab))
    return out


def main():
    cache = pd.read_parquet(W / 'r14n_npx_cache.parquet').set_index('smiles')
    benches = P.load_benches()
    grid = pd.read_csv(W / 'r14n_npx_grid.csv')
    out = {}
    for name, rows in benches.items():
        raw = P.bench_arrays(rows, cache)
        present = [r for r in raw if r['t'] is not None]
        entry = dict(n=len(raw), truth_present=len(present),
                     truth_in_table_rate=float(np.mean([r['tab'][r['t']] for r in present])),
                     leader_in_table_rate=float(np.mean([r['tab'][0] for r in raw])))
        best = grid[grid.bench == name].sort_values('dmrr', ascending=False).iloc[0]
        cfgs = {'deployed': (0.02, 0.6, 5, False),
                'best': (float(best.lead), float(best.altmin), int(best.depth), bool(best.drop_in_table))}
        for cov in ('raw', 'truth_in', 'truth_out'):
            data = with_coverage(raw, cov)
            for armname in ('full', 'demote_only', 'promote_only'):
                for cname, (lead, altmin, depth, drop) in cfgs.items():
                    d, m = arm(data, armname, lead, altmin, depth, drop)
                    key = f'{cov}|{armname}|{cname}'
                    entry[key] = dict(m, dmrr=float(d.mean()),
                                      ci=P.boot_ci(d), n_lists=len(data))
        out[name] = entry
        print(name, json.dumps(entry, indent=1), flush=True)
    (W / 'r14n_npx_decomp.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
