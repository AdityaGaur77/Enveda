"""Document frequency of radius-2 and radius-3 atom environments in the public
natural-product corpus of data/train.parquet (enveda-180 excluded: it duplicates
the visible test and is not a natural-product corpus).

For an atom a, env(a, r) is the Morgan bit of a's radius-r neighbourhood.  The
document frequency df[env] = number of distinct corpus structures that contain it.
Two positional isomers of one formula differ only at the atoms whose neighbourhood
contains the moved substituent, so *paired* differences isolate exactly those atoms.
"""
import sys, os, time, pickle, collections
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')
EXCLUDE = {'enveda-180', 'enveda-np-examples'}
OUT = 'analysis/deepseek/ideas2/dsr/work'
os.makedirs(OUT, exist_ok=True)


def atom_envs(mol, radius):
    bi = {}
    rdMolDescriptors.GetMorganFingerprint(mol, radius=radius, bitInfo=bi)
    env = {}
    for bit, lst in bi.items():
        for (aidx, rad) in lst:
            if rad == radius:
                env[aidx] = bit
    return env


def main(cap=0):
    t0 = time.time()
    pf = pq.ParquetFile('data/train.parquet')
    seen = {}
    for b in pf.iter_batches(columns=['ingest_lib', 'inchikey14', 'normalized_smiles'], batch_size=200000):
        libs = b.column(0).to_pylist(); ks = b.column(1).to_pylist(); ss = b.column(2).to_pylist()
        for lib, k, s in zip(libs, ks, ss):
            if lib in EXCLUDE or not s or k in seen:
                continue
            seen[k] = s
            if cap and len(seen) >= cap:
                break
        if cap and len(seen) >= cap:
            break
    print(f'{len(seen)} unique structures, {time.time()-t0:.0f}s', flush=True)
    df = {2: collections.Counter(), 3: collections.Counter()}
    bad = 0
    for i, (k, s) in enumerate(seen.items()):
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() == 0:
            bad += 1
            continue
        for r in (2, 3):
            df[r].update(set(atom_envs(m, r).values()))
        if i and i % 25000 == 0:
            print(i, f'{time.time()-t0:.0f}s', len(df[2]), len(df[3]), flush=True)
    print('bad', bad, 'bits', len(df[2]), len(df[3]), f'{time.time()-t0:.0f}s')
    with open(os.path.join(OUT, 'envdf.pkl'), 'wb') as f:
        pickle.dump({'df': df, 'n_struct': len(seen)}, f)
    print('wrote envdf.pkl')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
