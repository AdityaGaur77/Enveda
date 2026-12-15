"""Scratch probe 12: which grouping gives the benchmark's 499 np queries? Not a deliverable."""
import os
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')

q = pq.read_table(TRAIN, filters=[('ingest_lib', '=', 'enveda-np-examples')],
                  columns=['inchikey14', 'normalized_smiles', 'ionization_mode', 'adduct',
                           'precursor_mz', 'collision_energy_ev', 'collision_energy_orig',
                           'ms2_mzs']).to_pandas()
taut = rdMolStandardize.TautomerEnumerator()
q['ck'] = [Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if (m := Chem.MolFromSmiles(s)) is not None
           else '' for s in q.normalized_smiles]

def n(*cols):
    return q.groupby(list(cols), observed=True).ngroups

print('rows', len(q))
print('(ck, mode)                ', n('ck', 'ionization_mode'))
print('(ck, adduct)              ', n('ck', 'adduct'))
print('(ck, mode, ce)            ', n('ck', 'ionization_mode', 'collision_energy_ev'))
print('(ck, adduct, ce)          ', n('ck', 'adduct', 'collision_energy_ev'))
print('(ck, mode, ce_orig)       ', n('ck', 'ionization_mode', 'collision_energy_orig'))
print('(ck, adduct, ce_orig)     ', n('ck', 'adduct', 'collision_energy_orig'))
print('(ck, mode, prec)          ', n('ck', 'ionization_mode', 'precursor_mz'))
print('(ck, adduct, prec)        ', n('ck', 'adduct', 'precursor_mz'))
print('distinct ce values', q.collision_energy_ev.nunique(), 'nulls', q.collision_energy_ev.isna().sum())
print('distinct ce_orig values', q.collision_energy_orig.nunique())
print('distinct precursor_mz', q.precursor_mz.nunique())
