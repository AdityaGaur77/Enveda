"""How uniquely can the duplicate train row (the decoy) be identified WITHOUT reading train ms2 arrays?"""
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

D = 'C:/Users/adity/Downloads/Enveda/data/'
te = pq.read_table(D + 'test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz',
                                               'ms2_mzs', 'base_peak_intensity', 'instrument_type',
                                               'collision_energy_ev', 'collision_energy_orig']).to_pandas()
te['num_peaks'] = te.ms2_mzs.map(len)
tr = pq.read_table(D + 'train.parquet', columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula',
                                                'precursor_mz', 'adduct', 'num_peaks', 'base_peak_intensity',
                                                'instrument_type', 'collision_energy_ev',
                                                'collision_energy_orig']).to_pandas()
e = tr[tr.ingest_lib == 'enveda-180'].copy()
te['k'] = te.precursor_mz.round(4)
e['k'] = e.precursor_mz.round(4)

def report(name, keys):
    m = te.merge(e[['k'] + keys + ['normalized_smiles', 'molecular_formula']], on=['k'] + keys, how='left')
    g = m.groupby('spectrum_id').agg(ns=('normalized_smiles', 'nunique'), nf=('molecular_formula', 'nunique'),
                                     n=('normalized_smiles', 'size'))
    print(name, '| spectra matched', int(g.ns.notna().sum()), '| ns==1:', int((g.ns == 1).sum()),
          '| ns>1:', int((g.ns > 1).sum()), '| max ns', int(g.ns.max()), '| nf>1:', int((g.nf > 1).sum()))
    return m, g

report('A mz4+adduct', ['adduct'])
report('B +num_peaks', ['adduct', 'num_peaks'])
m, g = report('C +base_peak', ['adduct', 'num_peaks', 'base_peak_intensity'])
m, g = report('D +instrument', ['adduct', 'num_peaks', 'base_peak_intensity', 'instrument_type'])
m, g = report('E +ce_ev', ['adduct', 'num_peaks', 'base_peak_intensity', 'instrument_type', 'collision_energy_ev'])
m, g = report('F +ce_ev+ce_orig', ['adduct', 'num_peaks', 'base_peak_intensity', 'instrument_type',
                                   'collision_energy_ev', 'collision_energy_orig'])
print('ce_ev null frac train enveda', e.collision_energy_ev.isna().mean(), 'test', te.collision_energy_ev.isna().mean())
print('bpi null frac', e.base_peak_intensity.isna().mean(), te.base_peak_intensity.isna().mean())
