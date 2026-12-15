"""Adduct self-consistency inside one molecule_id.

One molecule_id = one compound, measured several times (1-16 spectra, ten adducts). So for every spectrum
   neutral_i = precursor_i - shift(adduct_i)
must be the SAME number, within the instrument's ppm. If the labels are right, the spread within a molecule is
a few ppm. Any molecule whose spectra disagree has at least one wrong adduct label -> the pipeline derives a
wrong neutral mass -> a wrong formula -> the truth is not in the list at all (part of the ~45 % that scores 0).

This is a test-set-internal signal: it needs no truth, only the requirement that the same compound has one mass.
Measure how many molecules are inconsistent, and whether a greedy re-assignment makes them agree.
"""
import io
import itertools
import sys

import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
pd.set_option('display.width', 220)

SHIFT = {
    '[M+H]+': 1.007276466, '[M+NH4]+': 18.03382555,
    '[M-H2O+H]+': 1.007276466 - 18.01056468, '[M-2H2O+H]+': 1.007276466 - 2 * 18.01056468,
    '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
    '[M-H]-': -1.007276466, '[M-H2O-H]-': -1.007276466 - 18.01056468,
    '[M+CH2O2-H]-': -1.007276466 + 46.00547934, '[M+Cl]-': 34.969402,
}
TEST = r'C:\Users\adity\Downloads\Enveda\data\test.parquet'

t = pd.read_parquet(TEST, columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs'])
t['molecule_id'] = t['molecule_id'].astype(str)
t['shift'] = t['adduct'].map(SHIFT)
print('spectra', len(t), '| molecules', t['molecule_id'].nunique(),
      '| unknown adducts', int(t['shift'].isna().sum()))


def spread(row):
    v = row.dropna().values
    if len(v) < 2:
        return np.nan
    return float((v.max() - v.min()) / np.median(v) * 1e6)


g = t.dropna(subset=['shift']).groupby('molecule_id').apply(
    lambda d: pd.Series(dict(n=len(d), adducts='+'.join(sorted(set(d['adduct']))),
                             neutral=d['precursor_mz'].sub(d['shift']).median(),
                             ppm_spread=(d['precursor_mz'].sub(d['shift'])).pipe(
                                 lambda v: (v.max() - v.min()) / v.median() * 1e6 if len(v) > 1 else np.nan))),
    include_groups=False)
print('\nspectra per molecule:', g['n'].value_counts().sort_index().to_dict())
multi = g[g['n'] > 1]
print(f'molecules with >1 spectrum: {len(multi)}')
print('within-molecule neutral-mass spread (ppm) quantiles:',
      {q: round(float(multi['ppm_spread'].quantile(q)), 1) for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)})
for tol in (5, 10, 20, 50, 100, 500):
    print(f'  molecules disagreeing by more than {tol:>4} ppm: {int((multi["ppm_spread"] > tol).sum()):3}'
          f'  ({(multi["ppm_spread"] > tol).mean():.3f})')

print('\nexamples of disagreeing molecules (>=3 spectra):')
bad = multi[multi['ppm_spread'] > 50].sort_values('ppm_spread', ascending=False).head(5)
for mid, r in bad.iterrows():
    d = t[(t['molecule_id'] == mid) & t['shift'].notna()]
    print(f'  {mid} n={len(d)} spread={r["ppm_spread"]:.0f} ppm')
    for rr in d.itertuples():
        print(f'     {rr.adduct:14} {rr.precursor_mz:9.4f} -> {rr.precursor_mz - rr.shift:9.4f}')

# how much of the disagreement can a re-assignment explain? try every adduct for every spectrum of the molecule
print('\ngreedy re-assignment: for each disagreement, is there an assignment of the ten shifts that puts every'
      '\nspectrum of the molecule on one neutral mass within 10 ppm?')
names = list(SHIFT)
fixed, tot = 0, 0
for mid, r in multi[multi['ppm_spread'] > 20].iterrows():
    d = t[(t['molecule_id'] == mid) & t['shift'].notna()]
    if len(d) > 4:
        continue
    tot += 1
    prec = d['precursor_mz'].values
    best = None
    for combo in itertools.product(range(len(names)), repeat=len(prec)):
        neut = prec - np.array([SHIFT[names[c]] for c in combo])
        s = (neut.max() - neut.min()) / np.median(neut) * 1e6
        if best is None or s < best[0]:
            best = (s, combo)
    if best and best[0] <= 10:
        fixed += 1
print(f'  tested {tot} molecules with >20 ppm spread; an alternative assignment reaches <=10 ppm for {fixed}'
      f' ({fixed / max(1, tot):.2f})')
