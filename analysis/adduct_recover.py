"""Can a wrong adduct label be recovered mechanically?

Two questions:
  1. When the recorded adduct misses the true neutral mass at 10 ppm, does exactly one *other* shift in the
     table land on it? If yes, the fix is "try all shifts" and it is safe (no model, no bet).
  2. Is there a physical test that picks the right shift without knowing the truth -- e.g. the neutral mass
     must be above the heaviest fragment, since fragments cannot be heavier than the precursor ion?
Also: what does the actual test file look like (adducts, and that same consistency check)?
"""
import io, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
pd.set_option('display.width', 220)
np.random.seed(0)

SHIFT = {
    '[M+H]+': 1.007276466, '[M+NH4]+': 18.03382555,
    '[M-H2O+H]+': 1.007276466 - 18.01056468, '[M-2H2O+H]+': 1.007276466 - 2 * 18.01056468,
    '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
    '[M-H]-': -1.007276466, '[M-H2O-H]-': -1.007276466 - 18.01056468,
    '[M+CH2O2-H]-': -1.007276466 + 46.00547934, '[M+Cl]-': 34.969402,
}
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
TRAIN = r'C:\Users\adity\Downloads\Enveda\data\train.parquet'
TEST = r'C:\Users\adity\Downloads\Enveda\data\test.parquet'
TOL = 10.0

pop = pd.read_csv(POP, usecols=['inchikey14', 'monoisotopic_mass'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
mass = dict(zip(pop['inchikey14'], pd.to_numeric(pop['monoisotopic_mass'], errors='coerce')))

t = pq.read_table(TRAIN, columns=['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs']).to_pandas()
t = t.dropna(subset=['inchikey14', 'adduct', 'precursor_mz'])
t['inchikey14'] = t['inchikey14'].astype(str)
t['precursor_mz'] = pd.to_numeric(t['precursor_mz'], errors='coerce')
t = t.dropna(subset=['precursor_mz'])
t = t.drop_duplicates(subset=['inchikey14', 'adduct', 'precursor_mz']).copy()
t['true_mass'] = t['inchikey14'].map(mass)
t = t[t['true_mass'].notna() & (t['true_mass'] > 30)].copy()
t['maxfrag'] = [float(np.max(a)) if a is not None and len(a) else np.nan for a in t['ms2_mzs']]
print('spectra', len(t), '| with fragments', int(t['maxfrag'].notna().sum()))

names = list(SHIFT)
res = {}
for nm in names:
    neutral = t['precursor_mz'] - SHIFT[nm]
    res[nm] = ((neutral - t['true_mass']).abs() / t['true_mass'] * 1e6 <= TOL)
ok = pd.DataFrame(res)
t['recorded_ok'] = [ok.at[i, a] if a in ok.columns else False for i, a in zip(t.index, t['adduct'])]
t['n_shifts_ok'] = ok.sum(axis=1)
t['has_true_shift'] = t['n_shifts_ok'] > 0

print('\n--- Q1: recorded adduct wrong, can another shift recover it? (train, adducts in the table)')
m = t['adduct'].isin(names)
sub = t[m]
print(f'spectra with a table adduct: {len(sub)}')
print(f'  recorded shift lands within {TOL:g} ppm : {sub["recorded_ok"].mean():.4f}')
wrong = sub[~sub['recorded_ok']]
print(f'  of the wrong ones ({len(wrong)}): a *different* shift lands on the truth: {wrong["has_true_shift"].mean():.4f}')
print('  number of shifts that land on the truth, among the wrong ones:',
      wrong['n_shifts_ok'].value_counts().head(5).to_dict())
print(f'  => recoverable ceiling from "try all shifts": +{len(wrong) * wrong["has_true_shift"].mean() / len(sub):.4f} of spectra')

print('\n--- Q2: does the fragment ceiling pick the right shift?')
s = sub[sub['maxfrag'].notna()].copy()
# the neutral mass must exceed every fragment m/z; use the recorded shift first, then fall back to the
# lightest shift that still clears the heaviest fragment
s['rec_phys'] = (s['precursor_mz'] - s['adduct'].map(SHIFT)) >= (s['maxfrag'] - 1.008)
print(f'  recorded shift passes the physical check: {s["rec_phys"].mean():.4f}')
print(f'  among recorded-wrong spectra: physical check passes: {s.loc[~s["recorded_ok"], "rec_phys"].mean():.4f}')
# of the shifts that clear the fragment ceiling AND land on the truth, is it uniquely the recorded one?
cand = {}
for nm in names:
    neutral = s['precursor_mz'] - SHIFT[nm]
    cand[nm] = ((neutral - s['true_mass']).abs() / s['true_mass'] * 1e6 <= TOL)
clear = {nm: (s['precursor_mz'] - SHIFT[nm]) >= (s['maxfrag'] - 1.008) for nm in names}
surv = pd.DataFrame({nm: (cand[nm] & clear[nm]) for nm in names})
s['n_surv'] = surv.sum(axis=1)
print('  shifts that both clear the fragments and land on the truth: distribution',
      s['n_surv'].value_counts().head(5).to_dict())
print(f'  truth among the physically admissible shifts: {(s["n_surv"] > 0).mean():.4f}')

print('\n--- Q3: the actual test file')
te = pq.read_table(TEST, columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ionization_mode']).to_pandas()
print('  adducts:', te['adduct'].value_counts().to_dict())
print('  not in the 10-shift table:', int((~te['adduct'].isin(names)).sum()))
te['maxfrag'] = [float(np.max(a)) if a is not None and len(a) else np.nan for a in te['ms2_mzs']]
te['neutral_rec'] = te['precursor_mz'] - te['adduct'].map(SHIFT)
bad_phys = te[(te['neutral_rec'] < te['maxfrag'] - 1.008)]
print(f'  spectra whose recorded neutral mass is BELOW their heaviest fragment (impossible): '
      f'{len(bad_phys)} / {len(te)} = {len(bad_phys)/len(te):.4f}')
print(f'  molecules affected: {bad_phys["molecule_id"].nunique()} / {te["molecule_id"].nunique()}')
if len(bad_phys):
    print(bad_phys[['molecule_id', 'adduct', 'precursor_mz', 'maxfrag', 'neutral_rec']].head(8).to_string())
