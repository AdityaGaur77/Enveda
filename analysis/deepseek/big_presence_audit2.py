"""Stage 2: add the 105.9M PubChem tier to the presence/decoy audit.

For each leak-free NP structure (sanpier validation split, NP-annotated):
  * is the truth in the PubChem tier (key match inside its +/-10 ppm window)?
  * how many distinct PubChem structures are in that window (decoy load),
  * how many of a store's window structures are NOT already in the PubChem window or the pool
    window (the *marginal* decoys a store would add).

python -3.14 -X utf8 analysis/deepseek/big_presence_audit2.py
Writes analysis/deepseek/work/big_presence_stage2.json
"""
import json, os, sys, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
PPM = 10.0
PC = os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-pubchem-tier')
POP = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-pubchem-popularity-prior')


def main():
    t0 = time.time()
    mols = pd.read_parquet(os.path.join(OUT, 'big_presence_stage1_mols.parquet'))
    keys = mols.key.astype(str).values
    mass = mols.mass.values.astype(float)
    K = set(keys)
    print('molecules', len(mols), flush=True)

    pm = pd.read_parquet(os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-v2-pool', 'pool_meta.parquet'),
                         columns=['key', 'mass']).drop_duplicates('key')
    pkey = pm.key.astype(str).values
    pmass = pm.mass.values.astype(float)
    o = np.argsort(pmass, kind='mergesort')
    pmass, pkey = pmass[o], pkey[o]

    pcm = np.load(os.path.join(PC, 'pc_mass.npy'), mmap_mode='r')
    pck = np.load(os.path.join(POP, 'pc_ik14.npy'), mmap_mode='r')
    print('pubchem tier', len(pcm), flush=True)

    rows = []
    for i, (k, t) in enumerate(zip(keys, mass)):
        lo = int(np.searchsorted(pcm, t * (1 - PPM / 1e6), 'left'))
        hi = int(np.searchsorted(pcm, t * (1 + PPM / 1e6), 'right'))
        wk = pck[lo:hi]
        uw = np.unique(wk)
        rows.append(dict(idx=i, key=k, pc_window=int(hi - lo), pc_uniq=int(len(uw)),
                         pc_truth=int(k.encode() in set(uw.tolist())) if len(uw) else 0,
                         pc_uniq_keys=None))
        # marginal pool decoys vs pubchem window
        plo = int(np.searchsorted(pmass, t * (1 - PPM / 1e6), 'left'))
        phi = int(np.searchsorted(pmass, t * (1 + PPM / 1e6), 'right'))
        pw = set(pkey[plo:phi].tolist())
        pcw = set(x.decode() for x in uw.tolist())
        rows[-1]['pool_window'] = len(pw)
        rows[-1]['pool_marginal'] = len(pw - pcw)
        rows[-1]['pool_truth'] = int(k in pw)
        if i % 200 == 0:
            print(f'  {i} {time.time()-t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    print(df[['pc_window', 'pc_uniq', 'pc_truth', 'pool_window', 'pool_marginal', 'pool_truth']].describe().to_string())
    print('truth in pubchem tier:', int(df.pc_truth.sum()), '/', len(df))
    print('truth in pool window:', int(df.pool_truth.sum()), '/', len(df))
    res = dict(n=len(df), ppm=PPM,
               pc_truth=int(df.pc_truth.sum()), pool_truth=int(df.pool_truth.sum()),
               pc_uniq_median=float(df.pc_uniq.median()), pc_uniq_p90=float(df.pc_uniq.quantile(.9)),
               pool_uniq_median=float(df.pool_window.median()), pool_marginal_median=float(df.pool_marginal.median()))
    print(res)
    df.to_parquet(os.path.join(OUT, 'big_presence_stage2_mols.parquet'))
    json.dump(res, open(os.path.join(OUT, 'big_presence_stage2.json'), 'w'), indent=2)
    print('done', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
