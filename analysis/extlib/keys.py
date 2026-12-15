"""Metric keys (tautomer-canonical InChIKey14, as src/metric.py) for the two downloaded extlibs.
Run with work/fiora_venv python -I. Reads parquet only (no pickles, no code from the downloads).
Out: work/extlib/stardj_keys.parquet, work/extlib/compact_keys.parquet"""
import sys, os
from multiprocessing import Pool
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'


def _key(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    global _T
    try:
        _T
    except NameError:
        RDLogger.DisableLog('rdApp.*')
        _T = rdMolStandardize.TautomerEnumerator()
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return Chem.MolToInchiKey(_T.Canonicalize(m))[:14]
    except Exception:
        return None


def run(smiles, nproc=10):
    u = list(dict.fromkeys(smiles))
    with Pool(nproc) as p:
        ks = p.map(_key, u, chunksize=200)
    return dict(zip(u, ks))


if __name__ == '__main__':
    W = f'{ROOT}/work/extlib'
    s = pd.read_parquet(f'{W}/dl/stardj/extlib.parquet', columns=['lib', 'inchikey14', 'smiles', 'precursor_mz', 'adduct', 'ion_mode'])
    m = run(s.smiles.tolist())
    s['mkey'] = s.smiles.map(m)
    s.to_parquet(f'{W}/stardj_keys.parquet', index=False)
    print('stardj', len(s), 'nokey', s.mkey.isna().sum(), flush=True)
    c = pd.read_parquet(f'{W}/dl/compact/extlib_compact.parquet')
    m = run(c.smiles.tolist())
    c['mkey'] = c.smiles.map(m)
    c.to_parquet(f'{W}/compact_keys.parquet', index=False)
    print('compact', len(c), 'nokey', c.mkey.isna().sum(), 'mkey!=metric_key', (c.mkey != c.metric_key).sum())
