"""Is the Acanthaceae public-table mass overlap with the hidden test real, or a mass-distribution artefact?

Method: permute the 858 structure masses among the 858 structures (preserves both mass
distributions), recount hits at several tolerances; compare with observed.
"""
import pathlib, json
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

props = pd.read_parquet(AC / 'spectra_meta_props.parquet').drop_duplicates('k14').reset_index(drop=True)
props['prefix'] = props.uid.str.split('_').str[0]
print('structures', len(props), 'prefix mix', props.prefix.value_counts().to_dict())

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
PROTON = 1.007276
AD = {'[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
      '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402}
te['nm'] = te.precursor_mz - te.adduct.map(AD)
te_mol = te.groupby('molecule_id').nm.median().reset_index()
tm = te_mol.nm.values
print('test molecules', len(tm), 'mass range', tm.min(), tm.max())

def count_hits(masses, tol_ppm):
    m = np.sort(masses)
    out = 0
    for x in tm:
        lo = np.searchsorted(m, x * (1 - tol_ppm * 1e-6))
        hi = np.searchsorted(m, x * (1 + tol_ppm * 1e-6))
        out += (hi > lo)
    return out

obs_mass = props.mw.values
rng = np.random.default_rng(0)
TOLS = (3, 5, 10, 20)
obs = {t: count_hits(obs_mass, t) for t in TOLS}
print('\nobserved hits:', obs)

null = {t: [] for t in TOLS}
N = 2000
for _ in range(N):
    perm = rng.permutation(obs_mass)
    for t in TOLS:
        null[t].append(count_hits(perm, t))
null = {t: np.array(v) for t, v in null.items()}
print('\npermuted-mass null (structure masses shuffled; mass distribution preserved):')
res = {}
for t in TOLS:
    mu, sd = null[t].mean(), null[t].std()
    z = (obs[t] - mu) / (sd if sd > 0 else 1)
    p = float((null[t] >= obs[t]).mean())
    print(f'  tol {t:>2} ppm: observed {obs[t]:>3}  null mean {mu:6.2f} sd {sd:5.2f}  z {z:7.1f}  p {p:.4f}')
    res[f'obs_{t}'] = obs[t]
    res[f'null_mean_{t}'] = round(float(mu), 3)
    res[f'null_sd_{t}'] = round(float(sd), 3)
    res[f'z_{t}'] = round(float(z), 1)
    res[f'p_{t}'] = p

# per-prefix observed hits (which part of the public table drives the overlap?)
for pref in sorted(props.prefix.unique()):
    sub = props[props.prefix == pref].mw.values
    print(f'  prefix {pref}: n={len(sub)} hits@10ppm={count_hits(sub,10)} hits@20ppm={count_hits(sub,20)}')

# formula sanity: are matched structures NP-like?
props['formula'] = props.formula.astype(str)
F = props.formula.str.extract(r'C(\d+)H(\d+)([NOPFClBrS])?')[1]
props['nC'] = pd.to_numeric(F, errors='coerce')
print('\ncarbon count distribution of public structures:', np.percentile(props.nC.dropna(), [10, 50, 90]))

(W / 'r12_ac_null.json').write_text(json.dumps(res, indent=2))
