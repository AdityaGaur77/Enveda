"""R14_NPX: price the NPX rank-1 knobs on the two real 400-molecule hidden submissions
(p531s_sub and p531dpt_sub baseline_submission.csv, final post-NPX+E180X order).

No truths exist for these lists (hidden), so this measures FIRE AVAILABILITY only:
per list, leader p_np / in_table, and whether an in-table alt with p>ALT_MIN sits
within depth {3,5,10,25}. Writes work/r14n_hidden400.json.
"""
import json
import pickle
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


def read(name):
    d = pd.read_csv(name, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(d.molecule_id, d.smiles)}


def main():
    model = pickle.load(open(W / 'r14n_npx_model.pkl', 'rb'))

    t = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    e180k = set(t.loc[t.ingest_lib == 'enveda-180', 'inchikey14'].dropna())
    np_ex = set(t.loc[t.ingest_lib == 'enveda-np-examples', 'inchikey14'].dropna())
    othk = set(t.loc[~t.ingest_lib.isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'].dropna())
    pm = pq.read_table(POOL, columns=['key', 'src']).to_pandas()
    nat = set(pm.loc[pm['src'] >= 2, 'key'].dropna())
    npt = pd.read_parquet(NAT, columns=['ik14', 'scorer_key'])
    nat |= set(npt.ik14.dropna()) | set(npt.scorer_key.dropna())
    table = set(npt.ik14.dropna()) | np_ex | nat
    tier_a = e180k - nat
    tier_b = (othk - e180k) - nat

    out = {}
    for tag, path in (('p531s', R / 'work/runlogs/p531s_sub/baseline_submission.csv'),
                      ('p531dpt', R / 'work/runlogs/p531dpt_sub/baseline_submission.csv')):
        lists = read(path)
        real = {m: c for m, c in lists.items() if len(c) >= 5}
        uniq = sorted({s for c in real.values() for s in c})
        F = {s: B.feats(s) for s in uniq}
        ok = [s for s in uniq if F[s] is not None]
        prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
        keyof = {s: B.key14(s) for s in uniq}
        p_of = {s: (float(prob[s]) if s in prob else None) for s in uniq}
        tab_of = {s: (keyof[s] in table) for s in uniq}
        a_of = {s: (keyof[s] in tier_a) for s in uniq}
        b_of = {s: (keyof[s] in tier_b) for s in uniq}

        n_lead = 0            # leader p<0.02 and not in table
        n_lead10 = 0          # leader p<0.10 and not in table
        leaders_a = leaders_b = 0
        fires = {}
        detail = []
        for m, c in real.items():
            p0 = p_of[c[0]]
            t0 = tab_of[c[0]]
            leaders_a += a_of[c[0]]
            leaders_b += b_of[c[0]]
            hit = [i for i in range(1, len(c)) if tab_of[c[i]] and p_of[c[i]] is not None and p_of[c[i]] > 0.60]
            hit04 = [i for i in range(1, len(c)) if tab_of[c[i]] and p_of[c[i]] is not None and p_of[c[i]] > 0.40]
            if p0 is not None and p0 < 0.10 and not t0:
                n_lead10 += 1
                if p0 < 0.02:
                    n_lead += 1
                    fires[(0.02, 0.6, 3)] = fires.get((0.02, 0.6, 3), 0) + (any(i < 3 for i in hit))
                    fires[(0.02, 0.6, 5)] = fires.get((0.02, 0.6, 5), 0) + (any(i < 5 for i in hit))
                    fires[(0.02, 0.6, 10)] = fires.get((0.02, 0.6, 10), 0) + (any(i < 10 for i in hit))
                    fires[(0.02, 0.6, 25)] = fires.get((0.02, 0.6, 25), 0) + bool(hit)
                    fires[(0.02, 0.4, 5)] = fires.get((0.02, 0.4, 5), 0) + (any(i < 5 for i in hit04))
                    fires[(0.02, 0.4, 10)] = fires.get((0.02, 0.4, 10), 0) + (any(i < 10 for i in hit04))
                    fires[(0.02, 0.4, 25)] = fires.get((0.02, 0.4, 25), 0) + bool(hit04)
            detail.append(dict(m=m, p0=p0, tab0=t0, first_alt=hit[:3]))
        out[tag] = dict(lists=len(real), leaders_tier_a=leaders_a, leaders_tier_b=leaders_b,
                        lead_eligible_p02=n_lead, lead_eligible_p10=n_lead10,
                        fires={f'{k[0]}|{k[1]}|{k[2]}': v for k, v in sorted(fires.items())},
                        p0_median=float(np.median([d['p0'] for d in detail if d['p0'] is not None])))
        print(tag, json.dumps(out[tag], indent=1), flush=True)
    (W / 'r14n_hidden400.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
