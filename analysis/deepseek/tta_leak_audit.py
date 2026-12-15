"""Leak audit of the TTA instrument (hardbench np stratum)."""
import numpy as np
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
SAN = f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1'
M = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
np_ = M[M.stratum == 'np']
mo = pd.read_parquet(f'{SAN}/molecules.parquet', columns=['key', 'split'])
trn = set(mo.key[mo.split == 'train'])
hold = set(mo.key[mo.split == 'validation'])
print('np molecules', len(np_), 'unique sanpier keys', np_.sanpier_key.nunique())
print('truth key in sanpier TRAIN fold:', int(np_.sanpier_key.isin(trn).sum()))
print('truth key in sanpier VALIDATION fold:', int(np_.sanpier_key.isin(hold).sum()))
print('official key14 in train fold:', int(np_.key.isin(trn).sum()), '/ validation:', int(np_.key.isin(hold).sum()))
S = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_spectra.parquet')
Sn = S[S.mid.isin(set(np_.mid))]
print('spectra libraries:', Sn.ingest_lib.value_counts().to_dict())
print('NIST rows (case-insensitive):', int(Sn.ingest_lib.astype(str).str.lower().str.contains('nist').sum()))
print('molecules with any enveda-np-examples spectrum:', Sn[Sn.ingest_lib == 'enveda-np-examples'].mid.nunique())
print('truth_win_rank<=25 on np:', float((np_.truth_win_rank <= 25).mean()), 'n>25:', int((np_.truth_win_rank > 25).sum()))
