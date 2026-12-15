"""Precompute the sanpier kit's per-structure features (features.structure: stereo-stripped tautomer-canonical
InChIKey14, canonical SMILES, formula, mass, Morgan r2 2048 fingerprint) for every SMILES of the synthetic parts, in
parallel. The kit's prepare.py does this one SMILES at a time on one core (~90 ms each: 7+ h for the GLACIER spectra on
Kaggle); kaggle_train.py loads this table into prepare's cache instead. Run with RDKit 2026.03.3 (the Kaggle version).

python analysis/synth/struct_cache.py DIR [DIR ...] --out struct_cache.parquet [--procs 14]
"""
import argparse
import glob
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1')


def quiet():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')


def one(s):
    from features import structure
    try:
        k, c, f, m, fp = structure(s, 2048)
        return s, k, c, f, float(m), np.packbits(fp.astype(np.uint8)).tobytes()
    except (ValueError, RuntimeError):
        return s, None, None, None, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    from rdkit import rdBase
    quiet()
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    t0 = time.time()
    smis = set()
    for d in a.dirs:
        for f in sorted(glob.glob(f'{d}/part_*.parquet')):
            smis.update(pq.read_table(f, columns=['smiles']).column('smiles').to_pylist())
    smis = sorted(smis)
    print('unique smiles', len(smis), f'{time.time() - t0:.0f}s', flush=True)
    rows = []
    with Pool(a.procs, initializer=quiet) as P:
        for i, r in enumerate(P.imap_unordered(one, smis, chunksize=256)):
            rows.append(r)
            if (i + 1) % 20000 == 0:
                print(i + 1, '/', len(smis), f'{time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows, columns=['smiles', 'key', 'canonical', 'formula', 'mass', 'fp_packed'])
    df.to_parquet(a.out, index=False)
    print('done', len(df), 'ok', int(df.key.notna().sum()), f'{time.time() - t0:.0f}s ->', a.out, flush=True)


if __name__ == '__main__':
    main()
