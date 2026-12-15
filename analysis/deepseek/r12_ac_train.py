"""Cross-reference Enveda's public Acanthaceae spectra_metadata against our train libraries.

Answers:
  - prefix semantics: which ingest_lib do 'e' / 'n' / 'g' structures belong to?
  - mass distribution per prefix (explains the hit enrichment / depletion)
  - for the 'e' structures that match a test molecule within 3 ppm: is that exact key a train
    structure (i.e. known from the competition train set) and under which library?
"""
import pathlib, json, collections
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

props = pd.read_parquet(AC / 'spectra_meta_props.parquet').drop_duplicates('k14').reset_index(drop=True)
props['prefix'] = props.uid.str.split('_').str[0]
print('--- mass distribution per prefix ---')
for p in sorted(props.prefix.unique()):
    s = props[props.prefix == p].mw
    print(f'  {p}: n={len(s)} p10={s.quantile(.1):.1f} p50={s.quantile(.5):.1f} p90={s.quantile(.9):.1f} '
          f'frac in test mass range [246,439]={np.mean((s>=246)&(s<=439)):.3f}')

tr = pd.read_parquet(ROOT / 'data' / 'train.parquet', columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'precursor_mz', 'adduct', 'ionization_mode'])
print('\ntrain ingest_lib counts:', tr.ingest_lib.value_counts().to_dict())

tr_keys = tr[['ingest_lib', 'inchikey14']].drop_duplicates()
print('train unique keys per lib:', tr_keys.groupby('ingest_lib').inchikey14.nunique().to_dict())

# map each public structure to train libs (by canonical key if we can recompute; else by smiles)
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()

train_by_smi = {}
for lib, grp in tr.groupby('ingest_lib'):
    train_by_smi[lib] = set(grp.normalized_smiles.dropna().astype(str))

train_key_set = collections.defaultdict(set)
for lib, grp in tr_keys.groupby('ingest_lib'):
    train_key_set[lib] = set(grp.inchikey14.astype(str))

rows = []
for _, r in props.iterrows():
    libs = [lib for lib, s in train_by_smi.items() if r.smi in s]
    rows.append((r.prefix, r.uid, r.k14, r.smi, ';'.join(libs) or '-'))
J = pd.DataFrame(rows, columns=['prefix', 'uid', 'k14', 'smi', 'train_libs'])
J.to_csv(AC / 'spectra_meta_trainlibs.csv', index=False)
print('\n--- public structure -> train library membership, by prefix ---')
for p in sorted(props.prefix.unique()):
    sub = J[J.prefix == p]
    c = collections.Counter()
    for libs in sub.train_libs:
        for l in libs.split(';'):
            c[l] += 1
    print(f'  {p} (n={len(sub)}): {dict(c.most_common(8))}')
    print(f'      in NO train lib: {(sub.train_libs == "-").sum()}')
