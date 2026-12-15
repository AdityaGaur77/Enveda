"""R14_NPX: price the rank-1 NPX rule on bench_npc (1016 queries x top-10 candidates).

bench_npc.json holds the truth SMILES per query; scores_jnliang4_bench_npc.json holds
the jnliang4 candidate list per query (10 candidates, best-first). Truth position is
found by InChIKey-14 match.
"""
import json, math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

import r14n_npx_build as B
import r14n_npx_price as P

RDLogger.DisableLog('rdApp.*')
R = Path(__file__).resolve().parents[2]
W = R / 'analysis/deepseek/work'
POOL = R / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet'
NAT = R / 'analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet'
TRAIN = R / 'data/train.parquet'


def main():
    import pickle
    model = pickle.load(open(W / 'r14n_npx_model.pkl', 'rb'))
    bench = json.load(open(R / 'work/r1bench/bench_npc.json'))
    scores = json.load(open(R / 'analysis/deepseek/r5bench/scores_jnliang4_bench_npc.json'))
    bench = [b for b in bench if b.get('mid') in scores and len(scores[b['mid']]) >= 2]
    print('queries with candidates', len(bench), flush=True)

    # truth key
    truth_key = {}
    for b in bench:
        truth_key[b['mid']] = B.key14(b['truth_smiles'])

    rows = []
    for b in bench:
        smis = [str(s) for s in scores[b['mid']]]
        t = next((i for i, s in enumerate(smis) if B.key14(s) == truth_key[b['mid']]), None)
        rows.append((b['mid'], smis, t))
    present = sum(1 for _, _, t in rows if t is not None)
    base = float(np.mean([P.rr(t + 1) if t is not None else 0.0 for _, _, t in rows]))
    print('truth present', present, 'base MRR@10', round(base, 4), flush=True)

    # tables
    t = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    np_ex = set(t.loc[t.ingest_lib == 'enveda-np-examples', 'inchikey14'].dropna())
    pm = pq.read_table(POOL, columns=['key', 'src']).to_pandas()
    npt = pd.read_parquet(NAT, columns=['ik14'])
    table = set(npt.ik14.dropna()) | np_ex | set(pm.loc[pm['src'] >= 2, 'key'].dropna())

    uniq = sorted({s for _, ss, _ in rows for s in ss})
    F = {s: B.feats(s) for s in uniq}
    ok = [s for s in uniq if F[s] is not None]
    prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
    p_of = {s: (float(prob[s]) if s in prob else None) for s in uniq}
    tab_of = {s: (B.key14(s) in table) for s in uniq}
    key_of = {s: B.key14(s) for s in uniq}

    data = [dict(mid=m, smis=ss, t=tt, n=len(ss),
                 p=[p_of[s] for s in ss], tab=[tab_of[s] for s in ss]) for m, ss, tt in rows]
    tt = [r for r in data if r['t'] is not None]
    print('truth_in_table', round(float(np.mean([r['tab'][r['t']] for r in tt])), 4),
          'truth_median_p', round(float(np.median([r['p'][r['t']] for r in tt if r['p'][r['t']] is not None])), 6),
          flush=True)

    out = dict(queries=len(data), truth_present=present, base_mrr10=base,
               truth_in_table=float(np.mean([r['tab'][r['t']] for r in tt])), grid=[])
    best = None
    for lead in (0.02, 0.05, 0.10, 0.20, 0.30):
        for altmin in (0.4, 0.5, 0.6, 0.7):
            for depth in (3, 5, 10):
                for drop in (False, True):
                    d = np.zeros(len(data))
                    fires = fixes = breaks = 0
                    for k, r in enumerate(data):
                        if r['n'] < 2:
                            continue
                        p, tab = r['p'], r['tab']
                        if p[0] is None or not (p[0] < lead):
                            continue
                        if not drop and tab[0]:
                            continue
                        alt = [i for i in range(1, min(depth, r['n'])) if tab[i] and p[i] is not None and p[i] > altmin]
                        if not alt:
                            continue
                        j = alt[0]
                        new = [j, 0] + [i for i in range(1, r['n']) if i != j]
                        fires += 1
                        old = (r['t'] + 1) if r['t'] is not None else 0
                        newr = (new.index(r['t']) + 1) if r['t'] is not None else 0
                        d[k] = P.rr(newr) - P.rr(old)
                        if old == 1 and newr != 1:
                            breaks += 1
                        if newr == 1 and old != 1:
                            fixes += 1
                    rec = dict(lead=lead, altmin=altmin, depth=depth, drop_in_table=drop,
                               fires=fires, fixes=fixes, breaks=breaks, dmrr=float(d.mean()),
                               ci=P.boot_ci(d))
                    out['grid'].append(rec)
                    if best is None or rec['dmrr'] > best['dmrr']:
                        best = rec
    out['best'] = best
    # jitter at the deployed fire count
    dep = next(r for r in out['grid'] if r['lead'] == 0.02 and r['altmin'] == 0.6 and r['depth'] == 5 and not r['drop_in_table'])
    out['deployed'] = dep
    rng = np.random.default_rng(5)
    draws = []
    for _ in range(200):
        d = np.zeros(len(data))
        picks = rng.choice(np.arange(len(data)), size=dep['fires'], replace=False)
        for k in picks:
            r = data[k]
            if r['n'] < 2:
                continue
            j = int(rng.integers(1, r['n']))
            new = [j, 0] + [i for i in range(1, r['n']) if i != j]
            old = (r['t'] + 1) if r['t'] is not None else 0
            newr = (new.index(r['t']) + 1) if r['t'] is not None else 0
            d[k] = P.rr(newr) - P.rr(old)
        draws.append(d.mean())
    draws = np.array(draws)
    out['jitter'] = dict(mean=float(draws.mean()), p95=float(np.percentile(draws, 95)),
                         max=float(draws.max()), draws=200)
    print(json.dumps(out, indent=2), flush=True)
    (W / 'r14n_bench_npc.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
