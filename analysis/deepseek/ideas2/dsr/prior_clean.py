"""Leak-free rebuild of the radius-3 environment df.

Removes from the corpus every structure that appears in the judge rows as either a
truth or a shipped rank-1 candidate, so no judged molecule can contribute to its own
document frequency.  Writes work/envdf_clean.pkl (radius 3 only).
"""
import sys, os, glob, time, pickle, collections
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

sys.stdout.reconfigure(encoding='utf-8')
RDLogger.DisableLog('rdApp.*')
W = 'analysis/deepseek/ideas2/dsr/work'
EXCLUDE_LIBS = {'enveda-180', 'enveda-np-examples'}


def judge_keys():
    rows = []
    for d in sorted(glob.glob('work/out_v69-fair*')):
        f = os.path.join(d, 'rank_rows.parquet')
        if os.path.exists(f):
            rows.append(pd.read_parquet(f)[['key', 'is_truth', 'final_rank']])
    R = pd.concat(rows, ignore_index=True)
    k = set(R.key.dropna().astype(str).str[:14])
    return k


def atom_envs(mol, radius=3):
    bi = {}
    rdMolDescriptors.GetMorganFingerprint(mol, radius=radius, bitInfo=bi)
    return {a: bit for bit, lst in bi.items() for (a, rad) in lst if rad == radius}


def main():
    t0 = time.time()
    ban = judge_keys()
    print('judged structures banned from corpus:', len(ban), flush=True)
    pf = pq.ParquetFile('data/train.parquet')
    seen = set()
    df = collections.Counter()
    n = 0
    for b in pf.iter_batches(columns=['ingest_lib', 'inchikey14', 'normalized_smiles'], batch_size=200000):
        libs = b.column(0).to_pylist(); ks = b.column(1).to_pylist(); ss = b.column(2).to_pylist()
        for lib, k, s in zip(libs, ks, ss):
            if lib in EXCLUDE_LIBS or not s or k in seen or str(k)[:14] in ban:
                continue
            seen.add(k)
            m = Chem.MolFromSmiles(s)
            if m is None or m.GetNumAtoms() == 0:
                continue
            df.update(set(atom_envs(m).values()))
            n += 1
            if n % 25000 == 0:
                print(n, f'{time.time()-t0:.0f}s', len(df), flush=True)
    print('structures', len(seen), 'bits', len(df), f'{time.time()-t0:.0f}s')
    with open(os.path.join(W, 'envdf_clean.pkl'), 'wb') as f:
        pickle.dump({'df': {3: df}, 'n_struct': len(seen), 'banned': len(ban)}, f)
    print('wrote envdf_clean.pkl')


if __name__ == '__main__':
    main()
