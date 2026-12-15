"""Sweep the NPX gate on the 12 real visible lists: which knob actually moves fires.

Writes work/r14n_real12_sweep.csv
"""
import json, pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

import r14n_npx_build as B

RDLogger.DisableLog('rdApp.*')
R = Path(__file__).resolve().parents[2]
O = R / 'analysis/deepseek/p524_kaggle_out'
W = R / 'analysis/deepseek/work'
POOL = R / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet'
NAT = O / 'natural_product_knowledge_table/natural_products.parquet'
TRAIN = R / 'data/train.parquet'


def key14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return (Chem.MolToInchiKey(m)[:14] or None) if m is not None else None
    except Exception:
        return None


def main():
    model = pickle.load(open(W / 'r14n_npx_model.pkl', 'rb'))
    d = pd.read_csv(O / 'submission_pre_npx.csv', dtype=str, keep_default_na=False)
    lists = {m: [s for s in v.split(';') if s] for m, v in zip(d.molecule_id, d.smiles)}
    real = [m for m in lists if len(lists[m]) >= 5]
    uniq = sorted({s for m in real for s in lists[m]})
    F = {s: B.feats(s) for s in uniq}
    ok = [s for s in uniq if F[s] is not None]
    prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
    p_of = {s: float(prob[s]) if s in prob else None for s in uniq}
    keyof = {s: key14(s) for s in uniq}

    t = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    np_ex = set(t.loc[t.ingest_lib == 'enveda-np-examples', 'inchikey14'].dropna())
    pm = pq.read_table(POOL, columns=['key', 'src']).to_pandas()
    npt = pd.read_parquet(NAT, columns=['ik14'])
    table = set(npt.ik14.dropna()) | np_ex | set(pm.loc[pm['src'] >= 2, 'key'].dropna())
    tab_of = {s: keyof[s] in table for s in uniq}

    rows = []
    for lead in (0.02, 0.05, 0.10, 0.20, 0.30):
        for altmin in (0.4, 0.5, 0.6, 0.7):
            for depth in (3, 5, 10, 25):
                fires = 0
                for m in real:
                    smis = lists[m]
                    p = [p_of[s] for s in smis]
                    tab = [tab_of[s] for s in smis]
                    if p[0] is None or not (p[0] < lead) or tab[0]:
                        continue
                    if any(tab[i] and p[i] is not None and p[i] > altmin for i in range(1, min(depth, len(smis)))):
                        fires += 1
                rows.append(dict(lead=lead, altmin=altmin, depth=depth, fires_12=fires,
                                 on_400=round(400 * fires / len(real), 1)))
    df = pd.DataFrame(rows)
    df.to_csv(W / 'r14n_real12_sweep.csv', index=False)
    print(df.to_string(index=False))
    print()
    print('depth effect at deployed lead/altmin:')
    print(df[(df.lead == 0.02) & (df.altmin == 0.6)].to_string(index=False))
    print()
    print('altmin effect at deployed lead/depth:')
    print(df[(df.lead == 0.02) & (df.depth == 5)].to_string(index=False))


if __name__ == '__main__':
    main()
