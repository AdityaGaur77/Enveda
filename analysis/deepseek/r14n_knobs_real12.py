"""R14_NPX: which knob actually moves the deployed gate on the 12 real lists?

For each depth 3/5/10/25 and each altmin 0.4/0.5/0.6/0.7, count rank-1 fires on
the 12 real lists (leader p<0.02, leader not in table). Also report the position
of the first in-table alternative with p>ALT_MIN per list.
"""
import json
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


def read(name):
    d = pd.read_csv(O / name, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(d.molecule_id, d.smiles)}


def main():
    import pickle
    model = pickle.load(open(W / 'r14n_npx_model.pkl', 'rb'))
    before = read('submission_pre_npx.csv')
    real = {m: c for m, c in before.items() if len(c) >= 5}

    t = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14']).to_pandas().drop_duplicates()
    np_ex = set(t.loc[t.ingest_lib == 'enveda-np-examples', 'inchikey14'].dropna())
    pm = pq.read_table(POOL, columns=['key', 'src']).to_pandas()
    nat = set(pm.loc[pm['src'] >= 2, 'key'].dropna())
    npt = pd.read_parquet(NAT, columns=['ik14', 'scorer_key'])
    nat |= set(npt.ik14.dropna()) | set(npt.scorer_key.dropna())
    table = set(npt.ik14.dropna()) | np_ex | nat

    uniq = sorted({s for c in real.values() for s in c})
    F = {s: B.feats(s) for s in uniq}
    ok = [s for s in uniq if F[s] is not None]
    prob = dict(zip(ok, model.predict_proba(np.stack([F[s] for s in ok]))[:, 1]))
    p_of = {s: (float(prob[s]) if s in prob else None) for s in uniq}
    tab_of = {s: (B.key14(s) in table) for s in uniq}

    out = {'lists': {}, 'grid': []}
    for m, c in real.items():
        p = [p_of[s] for s in c]
        tab = [tab_of[s] for s in c]
        pos = {}
        for am in (0.4, 0.5, 0.6, 0.7):
            hit = [i for i in range(1, len(c)) if tab[i] and p[i] is not None and p[i] > am]
            pos[am] = hit[:3]
        out['lists'][m] = dict(p0=p[0], tab0=tab[0], n_in_table=sum(tab), first_alt=pos)

    for depth in (3, 5, 10, 25):
        for am in (0.4, 0.5, 0.6, 0.7):
            f = 0
            for m, c in real.items():
                p = [p_of[s] for s in c]
                tab = [tab_of[s] for s in c]
                if p[0] is None or not (p[0] < 0.02) or tab[0]:
                    continue
                if any(tab[i] and p[i] is not None and p[i] > am for i in range(1, min(depth, len(c)))):
                    f += 1
            out['grid'].append(dict(depth=depth, altmin=am, fires_12=f, on_400=round(400 * f / len(real), 1)))
    print(pd.DataFrame(out['grid']).to_string(index=False), flush=True)
    print()
    for m, d in out['lists'].items():
        print(m, 'p0=%.2g' % d['p0'], 'toward alt positions', {k: v for k, v in d['first_alt'].items()}, flush=True)
    (W / 'r14n_knobs_real12.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
