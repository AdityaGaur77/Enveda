"""R14_NPX: price the ranks-2-25 NPX tail (the part that uses only p_np, so benches
can judge it honestly) over (lam, gamma), with a shuffled-p jitter control.

Writes work/r14n_tail.json
"""
import json, math
from pathlib import Path

import numpy as np
import pandas as pd

import r14n_npx_price as P

W = Path(__file__).resolve().parents[2] / 'analysis/deepseek/work'
LAMS = [0.0, 0.15, 0.35, 0.7, 1.0, 1.5]
GAMMAS = [0.5, 1.0, 1.5, 3.0]
CLIP = 4.0


def logit(x):
    if x is None:
        return 0.0
    x = min(max(float(x), 1e-6), 1 - 1e-6)
    return max(-CLIP, min(CLIP, math.log(x / (1 - x))))


def tail_order(p, lam, gamma, perm=None):
    n = len(p)
    idx = list(range(1, n))
    if perm is not None:
        vals = {i: logit(p[perm[i]]) for i in idx}
    else:
        vals = {i: logit(p[i]) for i in idx}
    rest = sorted(idx, key=lambda i: (-(-gamma * math.log(i + 1) + lam * vals[i]), i))
    return [0] + rest


def price(data, lam, gamma, rng=None):
    d = np.zeros(len(data))
    up = down = 0
    for k, r in enumerate(data):
        if r['n'] < 3 or r['t'] is None:
            continue
        perm = rng.permutation(r['n']) if rng is not None else None
        if perm is not None:
            perm = np.concatenate([[0], 1 + rng.permutation(r['n'] - 1)])
        order = tail_order(r['p'], lam, gamma, perm)
        new = order.index(r['t']) + 1
        old = r['t'] + 1
        d[k] = P.rr(new) - P.rr(old)
        up += new < old
        down += new > old
    return float(d.mean()), up, down


def main():
    cache = pd.read_parquet(W / 'r14n_npx_cache.parquet').set_index('smiles')
    benches = P.load_benches()
    out = {}
    for name, rows in benches.items():
        data = P.bench_arrays(rows, cache)
        e = dict(base_mrr25=float(np.mean([P.rr(r['t'] + 1) if r['t'] is not None else 0 for r in data])),
                 deployed=dict(zip(('dmrr', 'up', 'down'), price(data, 0.35, 1.5))))
        grid = []
        for lam in LAMS:
            for gamma in GAMMAS:
                m, up, down = price(data, lam, gamma)
                grid.append(dict(lam=lam, gamma=gamma, dmrr=m, up=up, down=down))
        best = max(grid, key=lambda g: g['dmrr'])
        e['best'] = best
        e['grid'] = grid
        # jitter control: shuffle p among the ranked candidates
        rng = np.random.default_rng(3)
        draws = []
        for _ in range(200):
            m, _, _ = price(data, best['lam'], best['gamma'], rng=rng)
            draws.append(m)
        draws = np.array(draws)
        e['jitter'] = dict(mean=float(draws.mean()), p95=float(np.percentile(draws, 95)),
                           max=float(draws.max()), draws=200)
        out[name] = e
        print(name, json.dumps({k: v for k, v in e.items() if k != 'grid'}, indent=1), flush=True)
        print(pd.DataFrame(grid).sort_values('dmrr', ascending=False).head(8).to_string(index=False), flush=True)
    (W / 'r14n_tail.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
