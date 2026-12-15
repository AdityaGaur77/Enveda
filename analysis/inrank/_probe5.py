"""Scratch probe 5: rdkit present? parquet read cost with filters. Not a deliverable."""
import os, time
import numpy as np, pandas as pd

try:
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    print('rdkit', rdkit.__version__)
    m = Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = g.GetFingerprintAsNumPy(m)
    print('fp sum', fp.sum(), 'formula', rdMolDescriptors.CalcMolFormula(m),
          'mass', round(rdMolDescriptors.CalcExactMolWt(m), 5),
          'ik14', Chem.MolToInchiKey(m)[:14])
except Exception as e:
    print('rdkit FAIL', type(e).__name__, e)

import pyarrow.parquet as pq
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
t0 = time.time()
pf = pq.read_table(TRAIN, filters=[('ingest_lib', 'in', ['gnps', 'massbank', 'mona'])],
                   columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'adduct',
                            'precursor_mz', 'ionization_mode', 'ms2_mzs',
                            'ms2_normalized_intensities', 'normalized_smiles'])
print('filtered read', len(pf), 'rows in %.1fs' % (time.time() - t0))
df = pf.to_pandas()
print(df.ingest_lib.value_counts().to_dict())
print('unique structures', df.inchikey14.nunique())
t0 = time.time()
pf2 = pq.read_table(TRAIN, columns=['ingest_lib'])
print('full 1-col read %.1fs' % (time.time() - t0))
