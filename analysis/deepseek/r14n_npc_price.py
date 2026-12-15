"""R14_NPX: price the rank-1 NPX rule on bench_npc (1016 NP queries x ~10 candidates,
truth key known), the bench the task asks to prefer.

Reuses the classifier + in_table from r14n_npx_build.
Writes work/r14n_npc_price.json
"""
import json, math, pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

import r14n_npx_build as B

RDLogger.DisableLog('rdApp.*')
R = Path(__file__).resolve().parents[2]
W = R / 'analysis/deepseek/work'
POOL = R / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet'
NAT = R / 'analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet'
TRAIN = R / 'data/train.parquet'

LEAD = [0.02, 0.05, 0.10, 0.20, 0.30]
ALTMIN = [0.4, 0.5, 0.6, 0.7]
DEPTH = [3, 5, 10]


def rr(r):
    return 1.0 / r if r > 0 else 0.0


def key14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return (Chem.MolToInchiKey(m)[:14] or None) if m is not None else None
    except Exception:
        return None


def table_keys():
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    ex = set(t.loc[t.ingest_lib == 'enveda-np-examples', 'inchikey14'].dropna())
    pm = pq.read_table(POOL, columns=['key', 'src']).to_pandas()
    npt = pd.read_parquet(NAT, columns=['ik14', 'scorer_key'])
    nat = set(npt.ik14.dropna()) | set(npt.scorer_key.dropna()) | set(pm.loc[pm['src'] >= 2, 'key'].dropna())
    return set(npt.ik14.dropna()) | ex | nat, nat


def load():
    bench = json.load(open(R / 'work/r1bench/bench_npc.json'))
    scores = json.load(open(R / 'analysis/deepseek/r5bench/scores_jnliang4_bench_npc.json'))
    lists = json.load(open(R / 'analysis/deepseek/r5bench/lists_npc.json'))
    truth_of = {str(b.get('mid')): str(b.get('key') or '')[:14] for b in bench}
    rows = []
    for mid, L in lists.items():
        cands = scores.get(mid)
        if not cands or len(L.get('top25') or []) < 2:
            continue  # only the 400 queries with 4-scorer coverage; >=2 candidates
        rows.append((mid, [str(s) for s in L['top25']], truth_of.get(mid, '')))
    return rows


def rule(order, p, tab, lead, altmin, depth, drop):
    n = len(order)
    if n < 2 or p[0] is None or not (p[0] < lead):
        return order, False
    if not drop and tab[0]:
        return order, False
    alt = [i for i in range(1, min(depth, n)) if tab[i] and p[i] is not None and p[i] > altmin]
    if not alt:
        return order, False
    j = alt[0]
    return [order[j], order[0]] + [order[i] for i in range(1, n) if i != j], True


def evaluate(data, lead, altmin, depth, drop):
    d = np.zeros(len(data))
    fires = fixes = breaks = 0
    for k, r in enumerate(data):
        old = r['t'] + 1 if r['t'] is not None else 0
        order, fired = rule(list(range(r['n'])), r['p'], r['tab'], lead, altmin, depth, drop)
        new = order.index(r['t']) + 1 if r['t'] is not None else 0
        d[k] = (rr(new) - rr(old)) if r['t'] is not None else 0.0
        if fired:
            fires += 1
            if old == 1 and new != 1:
                breaks += 1
            if new == 1 and old != 1:
                fixes += 1
    return dict(fires=fires, fixes=fixes, breaks=breaks, dmrr=float(d.mean())), d


def boot_ci(d, draws=5000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(draws, n))
    b = d[idx].mean(axis=1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def jitter(data, fires, depth, draws=200, seed=11):
    rng = np.random.default_rng(seed)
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
            old = r['t'] + 1 if r['t'] is not None else 0
            new = old
            if r['t'] is not None:
                order = [j, 0] + [i for i in range(1, r['n']) if i != j]
                new = order.index(r['t']) + 1
            d[k] = rr(new) - rr(old) if r['t'] is not None else 0.0
        out.append(d.mean())
    out = np.array(out)
    return dict(mean=float(out.mean()), p95=float(np.percentile(out, 95)), max=float(out.max()))


def split_half(data, seeds=200):
    rng = np.random.default_rng(7)
    n = len(data)
    deltas, picks = [], []
    for _ in range(seeds):
        perm = rng.permutation(n)
        a = [data[i] for i in perm[: n // 2]]
        b = [data[i] for i in perm[n // 2:]]
        best, bestv = None, -9e9
        for lead in LEAD:
            for am in ALTMIN:
                for dep in DEPTH:
                    for drop in (False, True):
                        m, _ = evaluate(a, lead, am, dep, drop)
                        if m['dmrr'] > bestv:
                            bestv, best = m['dmrr'], (lead, am, dep, drop)
        m, _ = evaluate(b, *best)
        deltas.append(m['dmrr'])
        picks.append(best)
    return dict(mean=float(np.mean(deltas)), p05=float(np.percentile(deltas, 5)),
                p50=float(np.percentile(deltas, 50)), p95=float(np.percentile(deltas, 95)),
                share_positive=float(np.mean(np.array(deltas) > 0)),
                most_picked=max(set(picks), key=picks.count))


def main():
    model = pickle.load(open(W / 'r14n_npx_model.pkl', 'rb'))
    table, nat = table_keys()
    rows = load()
    all_smis = sorted({s for _, c, _ in rows for s in c})
    print('queries', len(rows), 'candidates', len(all_smis), flush=True)
    F = {s: B.feats(s) for s in all_smis}
    ok = [s for s in all_smis if F[s] is not None]
    prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
    keyof = {s: key14(s) for s in all_smis}
    p_of = {s: (float(prob[s]) if s in prob else None) for s in all_smis}
    tab_of = {s: (keyof[s] in table) for s in all_smis}

    data = []
    for mid, cands, truth in rows:
        p = [p_of[s] for s in cands]
        tab = [tab_of[s] for s in cands]
        t = next((i for i, s in enumerate(cands) if keyof[s] == truth), None)
        data.append(dict(mid=mid, n=len(cands), p=p, tab=tab, t=t))
    present = [r for r in data if r['t'] is not None]
    print('truth present', len(present), '/', len(data), flush=True)
    if present:
        print('truth_in_table', round(float(np.mean([r['tab'][r['t']] for r in present])), 4),
              'leader_in_table', round(float(np.mean([r['tab'][0] for r in data if r['n']])), 4), flush=True)
    base = float(np.mean([rr(r['t'] + 1) if r['t'] is not None else 0 for r in data]))
    out = dict(queries=len(data), truth_present=len(present), base_mrr25=base,
               truth_in_table=float(np.mean([r['tab'][r['t']] for r in present])) if present else None,
               grid=[])
    for lead in LEAD:
        for am in ALTMIN:
            for dep in DEPTH:
                for drop in (False, True):
                    m, d = evaluate(data, lead, am, dep, drop)
                    ci = boot_ci(d)
                    out['grid'].append(dict(lead=lead, altmin=am, depth=dep, drop_in_table=drop, **m,
                                            ci_lo=ci[0], ci_hi=ci[1]))
    best = max(out['grid'], key=lambda g: g['dmrr'])
    out['best'] = best
    out['deployed'] = next(g for g in out['grid'] if (g['lead'], g['altmin'], g['depth'], g['drop_in_table']) == (0.02, 0.6, 5, False))
    out['jitter_best'] = jitter(data, best['fires'], best['depth'])
    out['jitter_deployed'] = jitter(data, out['deployed']['fires'], 5)
    out['split_half'] = split_half(data)
    (W / 'r14n_npc_price.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'grid'}, indent=1), flush=True)
    print(pd.DataFrame(out['grid']).sort_values('dmrr', ascending=False).head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
