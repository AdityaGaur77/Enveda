"""Check 1: peaks_view('base') must be bit-identical to features.peaks on every np bench spectrum."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r'C:/Users/adity/Downloads/Enveda/analysis/deepseek')
from tta_build import peaks_view, san_mod  # noqa: E402

ROOT = r'C:/Users/adity/Downloads/Enveda'
feat = san_mod()['features']
cfg = json.load(open(f'{ROOT}/ext/sanpier__casmi-spectrum-model-v1/config.json'))
S = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_spectra.parquet')
M = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
S = S[S.mid.isin(set(M.mid[M.stratum == 'np']))]
bad = 0
n = 0
for r in S.itertuples():
    try:
        a, na = feat.peaks(r.mz, r.it, r.prec, cfg['max_peaks'])
    except (ValueError, TypeError):
        continue
    b, nb = peaks_view(r.mz, r.it, r.prec, 'base', cfg['max_peaks'])
    n += 1
    if na != nb or not np.array_equal(a, b):
        bad += 1
print('spectra compared', n, 'mismatch', bad)
assert bad == 0
print('OK base view == features.peaks')
