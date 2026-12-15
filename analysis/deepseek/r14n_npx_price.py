"""R14_NPX step 2: price the rank-1 NPX rule on a knob grid, per bench.

Reads the cache produced by r14n_npx_build.py.
Writes work/r14n_npx_grid.csv, work/r14n_npx_price.json, and prints tables.
"""
import itertools, json, math, pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'analysis/deepseek/work'

LEAD = [0.02, 0.05, 0.10, 0.20, 0.30]
ALTMIN = [0.4, 0.5, 0.6, 0.7]
DEPTH = [3, 5, 10]
DROP = [False, True]  # True = do not require leader to be absent from the table


def load_benches():
    out = {}
    rows = []
    for k in (0, 1, 2):
        d = pd.read_parquet(ROOT / f'work/out_v69-fair{k}/rank_rows.parquet',
                            columns=['mid', 'smiles', 'sub_rank', 'is_truth'])
        d = d[d.sub_rank <= 25].sort_values(['mid', 'sub_rank'])
        for mid, g in d.groupby('mid'):
            rows.append((str(mid), [str(s) for s in g.smiles],
                         next((i for i, f in enumerate(g.is_truth) if int(f)), None)))
    out['v69fair'] = rows

    c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
    c['final_rank'] = pd.to_numeric(c.final_rank, errors='coerce')
    rows = []
    for qk, g in c.sort_values(['qk', 'final_rank']).groupby('qk', sort=False):
        rows.append((str(qk), [str(s) for s in g.smiles],
                     next((i for i, f in enumerate(g.is_truth) if int(f)), None)))
    out['web1208v69'] = rows

    sc = pickle.load(open(W / 'r8_tims_scores_300.pkl', 'rb'))
    rows = []
    for r in sc['rows']:
        cp, v11 = np.asarray(r['cp'], float), np.asarray(r['v11'], float)

        def z(x):
            m, s = np.nanmean(x), np.nanstd(x)
            return (x - m) / (s if s > 0 else 1.0)
        order = np.argsort(-(z(cp) + z(v11)), kind='stable')[:25]
        rows.append((str(r['qk']), [str(r['smiles'][i]) for i in order],
                     next((i for i, i0 in enumerate(order) if r['keys'][i0] == r['qk']), None)))
    out['tims104'] = rows
    return out


def rr(rank):
    return 1.0 / rank if rank > 0 else 0.0


def truth_rank(order, t):
    if t is None:
        return 0
    return order.index(t) + 1


def rule(order, p, tab, lead, altmin, depth, drop, rng=None):
    """Deployed npx_reorder rank-1 step only. Returns (new_order, fired, alt_pos)."""
    n = len(order)
    if n < 2:
        return order, False, None
    p0 = p[0]
    if p0 is None or not (p0 < lead):
        return order, False, None
    if not drop and tab[0]:
        return order, False, None
    alt = [i for i in range(1, min(depth, n))
           if tab[i] and p[i] is not None and p[i] > altmin]
    if not alt:
        return order, False, None
    j = alt[0]
    new = [order[j], order[0]] + [order[i] for i in range(1, n) if i != j]
    return new, True, j


def full_reorder(p, tab, n, lam=0.35, gamma=1.5, clip=4.0):
    """Entire deployed npx_reorder (rank-1 swap + ranks 2-25 sort by -g*ln(r)+lam*logit p)."""
    if n < 2:
        return list(range(n))

    def logit(x):
        if x is None:
            return 0.0
        x = min(max(float(x), 1e-6), 1 - 1e-6)
        return max(-clip, min(clip, math.log(x / (1 - x))))

    order, _fired, _ = rule(list(range(n)), p, tab, 0.02, 0.60, 5, False)
    head, rest = order[0], order[1:]
    rest = sorted(rest, key=lambda i: (-(-gamma * math.log(i + 1) + lam * logit(p[i])), i))
    return [head] + rest


def bench_arrays(rows, cache):
    """rows -> per-molecule (order, p, tab, truth_pos). Candidates absent from the cache get p=None."""
    data = []
    for mid, smis, t in rows:
        p = [None if s not in cache.index or pd.isna(cache.loc[s, 'p_np']) else float(cache.loc[s, 'p_np'])
             for s in smis]
        tab = [bool(cache.loc[s, 'in_table']) if s in cache.index else False for s in smis]
        data.append(dict(mid=mid, smis=smis, p=p, tab=tab, t=t, n=len(smis)))
    return data


def evaluate(data, lead, altmin, depth, drop):
    d = np.zeros(len(data))
    fires = fixes = breaks = 0
    for k, r in enumerate(data):
        order = list(range(r['n']))
        old = truth_rank(order, r['t'])
        new_order, fired, _ = rule(order, r['p'], r['tab'], lead, altmin, depth, drop)
        new = truth_rank(new_order, r['t'])
        d[k] = rr(new) - rr(old)
        if fired:
            fires += 1
            if old == 1 and new != 1:
                breaks += 1
            if new == 1 and old != 1:
                fixes += 1
    return dict(fires=fires, fixes=fixes, breaks=breaks, dmrr=float(d.mean())), d


def boot_ci(d, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(draws, n))
    b = d[idx].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def split_half(data, cache):
    """200 random 50/50 splits: pick grid config on half A, report its delta on half B."""
    rng = np.random.default_rng(7)
    n = len(data)
    deltas, picks = [], []
    for _ in range(200):
        perm = rng.permutation(n)
        a = [data[i] for i in perm[: n // 2]]
        b = [data[i] for i in perm[n // 2:]]
        best, bestv = None, -9e9
        for lead, altmin, depth, drop in itertools.product(LEAD, ALTMIN, DEPTH, DROP):
            m, _ = evaluate(a, lead, altmin, depth, drop)
            if m['dmrr'] > bestv:
                bestv, best = m['dmrr'], (lead, altmin, depth, drop)
        m, _ = evaluate(b, *best)
        deltas.append(m['dmrr'])
        picks.append(best)
    return dict(mean=float(np.mean(deltas)), p05=float(np.percentile(deltas, 5)),
                p50=float(np.percentile(deltas, 50)), p95=float(np.percentile(deltas, 95)),
                share_positive=float(np.mean(np.array(deltas) > 0)),
                most_picked=max(set(picks), key=picks.count))


def jitter_control(data, fires, depth, draws=200):
    """Same fire count, random destination within depth on randomly chosen lists."""
    rng = np.random.default_rng(11)
    out = []
    n = len(data)
    for _ in range(draws):
        d = np.zeros(n)
        picks = rng.choice(np.arange(n), size=min(fires, n), replace=False)
        for k in picks:
            r = data[k]
            if r['n'] < 2:
                continue
            j = int(rng.integers(1, min(depth, r['n'])))
            order = list(range(r['n']))
            old = truth_rank(order, r['t'])
            new_order = [order[j], order[0]] + [order[i] for i in range(1, r['n']) if i != j]
            d[k] = rr(truth_rank(new_order, r['t'])) - rr(old)
        out.append(d.mean())
    out = np.array(out)
    return dict(mean=float(out.mean()), p95=float(np.percentile(out, 95)), max=float(out.max()))


def main():
    cache = pd.read_parquet(W / 'r14n_npx_cache.parquet').set_index('smiles')
    benches = load_benches()
    summary = {}
    grid_rows = []
    for name, rows in benches.items():
        data = bench_arrays(rows, cache)
        present = [r for r in data if r['t'] is not None]
        base = float(np.mean([rr(r['t'] + 1) if r['t'] is not None else 0.0 for r in data]))
        tt = [r for r in data if r['t'] is not None]
        truth_in_table = float(np.mean([r['tab'][r['t']] for r in tt])) if tt else float('nan')
        truth_p = [r['p'][r['t']] for r in tt if r['p'][r['t']] is not None]
        nontruth_p = [v for r in tt for i, v in enumerate(r['p'])
                      if i != r['t'] and v is not None]
        full = None
        # full deployed npx_reorder delta
        fd = []
        for r in tt:
            new = full_reorder(r['p'], r['tab'], r['n'])
            fd.append(rr(new.index(r['t']) + 1) - rr(r['t'] + 1))
        summary[name] = dict(
            molecules=len(data), truth_present=len(present), base_mrr25=base,
            truth_in_table_rate=truth_in_table,
            truth_median_p_np=float(np.median(truth_p)) if truth_p else None,
            nontruth_median_p_np=float(np.median(nontruth_p)) if nontruth_p else None,
            full_npx_dmrr_present=float(np.mean(fd)) if fd else None,
        )
        for lead, altmin, depth, drop in itertools.product(LEAD, ALTMIN, DEPTH, DROP):
            m, d = evaluate(data, lead, altmin, depth, drop)
            ci = boot_ci(d)
            grid_rows.append(dict(bench=name, lead=lead, altmin=altmin, depth=depth,
                                  drop_in_table=drop, **m, ci_lo=ci[0], ci_hi=ci[1]))
        best = max((g for g in grid_rows if g['bench'] == name), key=lambda g: g['dmrr'])
        summary[name]['best'] = {k: best[k] for k in
                                 ('lead', 'altmin', 'depth', 'drop_in_table', 'fires', 'fixes',
                                  'breaks', 'dmrr', 'ci_lo', 'ci_hi')}
        summary[name]['split_half'] = split_half(data, cache)
        summary[name]['jitter'] = jitter_control(data, best['fires'], best['depth'])
        summary[name]['jitter_default'] = jitter_control(data, next(
            g['fires'] for g in grid_rows if g['bench'] == name and
            (g['lead'], g['altmin'], g['depth'], g['drop_in_table']) == (0.02, 0.6, 5, False)), 5)
        print(name, json.dumps(summary[name], indent=2, default=str), flush=True)

    df = pd.DataFrame(grid_rows)
    df.to_csv(W / 'r14n_npx_grid.csv', index=False)
    (W / 'r14n_npx_price.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    # compact tables
    for name in benches:
        g = df[df.bench == name]
        print('\n==', name, 'base', round(summary[name]['base_mrr25'], 4))
        print(g[g.drop_in_table == False].sort_values('dmrr', ascending=False).head(12).to_string(index=False))
        print('-- drop in_table --')
        print(g[g.drop_in_table == True].sort_values('dmrr', ascending=False).head(6).to_string(index=False))


if __name__ == '__main__':
    main()
