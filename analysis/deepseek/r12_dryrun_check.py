"""Is the LOCAL data/test.parquet the scored hidden set, and what are the train copies?

Checks
1. test.parquet shape vs the competition data-page description of the hidden set
   (~1,500 spectra of ~400 molecules, 1-16 spectra/molecule, median 3, masses 157-1,159 Da
   median 348, ten adducts, timsTOF only).
2. train.parquet schema (official 18 columns?) and whether a source/library column exists.
3. The 400 exact train copies: their metadata, whether the label is mass-consistent
   (already known: 100% within 5 ppm) and whether the structures look like plant NPs
   (np_likeness in pool_meta) or drug-like.
4. Whether the copies are *spectra-identical* or only precursor-identical (i.e. is the
   hidden test literally a subset of public train rows?).
"""
import pathlib, collections, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / 'data'
W = ROOT / 'analysis' / 'deepseek' / 'work'

te = pd.read_parquet(D / 'test.parquet')
print('=== test.parquet ===')
print('rows', len(te), 'molecules', te.molecule_id.nunique())
spc = te.groupby('molecule_id').size()
print('spectra/molecule: min %d max %d median %d mean %.2f' % (spc.min(), spc.max(), spc.median(), spc.mean()))
print('columns:', list(te.columns))
if 'adduct' in te.columns:
    print('adducts:', te.adduct.value_counts().to_dict())
if 'ionization_mode' in te.columns:
    print('ion modes:', te.ionization_mode.value_counts().to_dict())
if 'instrument_type' in te.columns:
    print('instruments:', te.instrument_type.value_counts().to_dict())
if 'collision_energy_ev' in te.columns:
    ce = te.collision_energy_ev.map(lambda x: str(x))
    print('CE list shapes:', collections.Counter(ce.map(lambda s: s.count(',') + 1)).most_common(8))
    print('example CE:', te.collision_energy_ev.head(3).tolist())
if 'precursor_mz' in te.columns:
    pm = te.precursor_mz
    print('precursor_mz: min %.3f median %.3f max %.3f' % (pm.min(), pm.median(), pm.max()))
print('ms2 peak counts: median', int(np.median(te.ms2_mzs.map(len))), 'mean %.1f' % te.ms2_mzs.map(len).mean())
print('base_peak_intensity: median %.0f' % te.base_peak_intensity.median())

print('\n=== train.parquet schema ===')
pf = pq.ParquetFile(D / 'train.parquet')
print('rows', pf.metadata.num_rows)
print('cols', pf.schema_arrow.names)

# is the local train identical to the zip copy? (already checked: first 64 MiB md5 equal)
print('\n=== copy metadata sample ===')
F = pd.read_parquet(W / 'r12_exact_copies.parquet')
print(F.head(3).to_string(index=False))

# pool_meta np_likeness for the copy structures
pool_path = ROOT / 'ext' / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet'
if pool_path.exists():
    P = pd.read_parquet(pool_path)
    print('\npool_meta cols:', list(P.columns), 'rows', len(P))
    print('src counts:', P.src.value_counts().head(15).to_dict())
    pm_idx = {}
    for i, s in enumerate(P.smiles.astype(str)):
        pm_idx.setdefault(s, i)
    hit = [pm_idx.get(s) for s in F.smiles.astype(str)]
    F2 = F.copy()
    F2['pool_idx'] = hit
    sub = P.iloc[[i for i in hit if i is not None]] if any(i is not None for i in hit) else None
    if sub is not None:
        nl = pd.Series(hit).map(lambda i: P.iloc[i].np_likeness if i is not None else np.nan)
        print('copies in pool: %d/%d' % (nl.notna().sum(), len(F)))
        print('copy np_likeness: median %.3f  p10 %.3f p90 %.3f' % (nl.median(), nl.quantile(.1), nl.quantile(.9)))
        print('pool  np_likeness: median %.3f  p10 %.3f p90 %.3f' % (P.np_likeness.median(), P.np_likeness.quantile(.1), P.np_likeness.quantile(.9)))
        print('copy src counts:', P.iloc[[i for i in hit if i is not None]].src.value_counts().to_dict())
    F2.to_parquet(W / 'r12_copy_poolinfo.parquet', index=False)
