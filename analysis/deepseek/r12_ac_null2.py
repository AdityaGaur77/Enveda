"""Proper null: is the public Acanthaceae structure table enriched for the hidden test masses?

Null = random subsets of the SAME-size structure sets drawn from our 710k pool (same chemical
universe, same mass distribution), scored identically.
Also: report the hit rate per source prefix against the pool null.
"""
import pathlib, json
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

props = pd.read_parquet(AC / 'spectra_meta_props.parquet').drop_duplicates('k14').reset_index(drop=True)
props['prefix'] = props.uid.str.split('_').str[0]

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
PROTON = 1.007276
AD = {'[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
      '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402}
te['nm'] = te.precursor_mz - te.adduct.map(AD)
tm = te.groupby('molecule_id').nm.median().values

pm = pd.read_parquet(ROOT / 'ext' / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet')
pool_mass = pm.mass.values.astype(float)
print('pool', len(pool_mass), 'mass range', pool_mass.min(), pool_mass.max())
print('pool src mix:', pm.src.value_counts().to_dict())

def hit_count(masses, tol_ppm):
    m = np.sort(np.asarray(masses, float))
    lo = np.searchsorted(m, tm * (1 - tol_ppm * 1e-6))
    hi = np.searchsorted(m, tm * (1 + tol_ppm * 1e-6))
    return int((hi > lo).sum())

rng = np.random.default_rng(0)
TOLS = (3, 5, 10, 20)
res = {}

for pref, sub in [('ALL', props)] + [(p, props[props.prefix == p]) for p in sorted(props.prefix.unique())]:
    n = len(sub)
    obs = {t: hit_count(sub.mw.values, t) for t in TOLS}
    # null: random n-structure subsets of the pool
    nulls = {t: [] for t in TOLS}
    for _ in range(300):
        idx = rng.choice(len(pool_mass), size=n, replace=False)
        for t in TOLS:
            nulls[t].append(hit_count(pool_mass[idx], t))
    line = []
    for t in TOLS:
        a = np.array(nulls[t])
        mu, sd = a.mean(), a.std()
        z = (obs[t] - mu) / (sd if sd > 0 else 1)
        p = float((a >= obs[t]).mean())
        line.append(f'{t}ppm obs={obs[t]:>3} null={mu:5.2f}±{sd:4.2f} z={z:6.1f} p={p:.4f}')
        res[f'{pref}_obs_{t}'] = int(obs[t])
        res[f'{pref}_null_{t}'] = [round(float(mu), 3), round(float(sd), 3), round(float(z), 1), p]
    print(f'\n[{pref}] n={n}')
    for L in line:
        print('   ', L)

(W / 'r12_ac_null.json').write_text(json.dumps(res, indent=2, default=float))
print('\nwrote', W / 'r12_ac_null.json')
