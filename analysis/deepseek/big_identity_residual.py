"""How much of the "class 3" population is a real structural gap, and how much is a key convention?

`big_presence_stage4.py` defines class 3 as `inchikey14 NOT IN pool.key`. The pool's `key` column is the
tautomer-canonical InChIKey-14 (99.81 % of an 8,000-row sample equals canon(own SMILES)), while
train.parquet's `inchikey14` is raw. For every molecule whose two keys differ, the same structure is
therefore counted absent.

For the whole 4,243-row class-3 population, its 908-row timsTOF stratum and its 894-row timsTOF
no-specialty-store stratum this measures:
  verbatim - the truth SMILES string occurs in the pool verbatim
  canon    - canon(truth) key is in the pool key column
  residual - neither: a structure the pool really does not hold

  py -3.14 -X utf8 analysis/deepseek/big_identity_residual.py -> work/big_identity_residual.json
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import big_identity_canon as B

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
POOL = os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet')


def main():
    t0 = time.time()
    pm = pd.read_parquet(POOL, columns=['key', 'smiles'])
    pm['key'] = pm.key.astype(str)
    pool_keys = set(pm.key.tolist())
    verb = set(pm.smiles.tolist())
    print('pool rows', len(pm), 'keys', len(pool_keys), f'{time.time()-t0:.0f}s', flush=True)

    c3 = pd.read_parquet(os.path.join(OUT, 'big_presence_class3_pool.parquet'))
    c3['key'] = c3.key.astype(str)
    flags = [c for c in c3.columns if c.startswith('in_')]
    r = B.pmap_guard(B._work, c3.smi.tolist(), chunk=1000, timeout=300)
    c3['ik_can'] = [(x['ik14'] if x else '') for x in r]
    c3['verbatim'] = c3.smi.isin(verb).to_numpy()
    c3['canon'] = [k in pool_keys for k in c3.ik_can]
    print('class3 canonicalised', f'{time.time()-t0:.0f}s', flush=True)

    def stats(df, tag):
        d = dict(n=len(df), parsed=int(df.ik_can.ne('').sum()),
                 verbatim=int(df.verbatim.sum()), canon=int(df.canon.sum()),
                 residual=int((~df.verbatim & ~df.canon).sum()),
                 frac_verbatim=round(float(df.verbatim.mean()), 5),
                 frac_canon=round(float(df.canon.mean()), 5))
        print(f'{tag:15s} n={d["n"]:5d} parsed={d["parsed"]:5d} verbatim={d["verbatim"]:5d} '
              f'canon={d["canon"]:5d} residual={d["residual"]:4d}', flush=True)
        return d

    tim = c3[c3.inst.astype(str).str.contains('tims', case=False)]
    res = dict(all_class3=stats(c3, 'all class3'),
               tims_class3=stats(tim, 'tims class3'),
               tims_no_store=stats(tim[~tim[flags].any(axis=1)], 'tims no-store'))
    resid = c3[~c3.verbatim & ~c3.canon]
    res['residual_instruments'] = {str(k): int(v) for k, v in resid.inst.value_counts().head(10).items()}
    res['residual_in_pool_by_canon_but_different_smiles'] = int((~c3.verbatim & c3.canon).sum())
    json.dump(res, open(os.path.join(OUT, 'big_identity_residual.json'), 'w'), indent=2)
    print(json.dumps(res, indent=1), flush=True)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
