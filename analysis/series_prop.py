"""How much of the test set is reachable by SERIES PROPAGATION between test molecules?

Idea: two natural products that differ by one biosynthetic building block (hexose, deoxyhexose, pentose,
glucuronic acid, acetyl, methyl, ...) are an extremely common motif in plant/fungal extracts. If molecule A's
structure is confidently known (rank 1 with library support), molecule B's structure can be *generated* as
A + offset instead of searched. That is a class-3 lever: it produces structures that no database lookup can
reach, using only the test set itself.

The idea is only worth a build if a decent share of molecules have such a partner. Measure that upper bound on
the 400-molecule stand-in, whose true structures are known.
"""
import io
import sys

import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
pd.set_option('display.width', 220)

TRUTH = r'C:\Users\adity\Downloads\Enveda\work\validation_intel\visible_test_truth.parquet'
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
PPM = 10.0

# biosynthetic building blocks and common decorations (exact monoisotopic masses, neutral)
OFFS = {
    'hexose +162': 162.052824, 'deoxyhexose +146': 146.057909, 'pentose +132': 132.042259,
    'glucuronic +176': 176.032089, 'acetyl +42': 42.010565, 'methyl +14': 14.015650,
    'H2O +18': 18.010565, 'malonyl +86': 86.000394, 'sulfate +80': 79.956815,
    'caffeoyl +162': 162.031694, 'coumaroyl +146': 146.036779, 'galloyl +152': 152.010959,
    'rhamnose+O +162': 162.089209, 'N-acetylhexosamine +203': 203.079373,
    'glucose-H2O +144': 144.042259, 'C2H2 +26': 26.015650, 'C5H8 +68': 68.062600,
}

pop = pd.read_csv(POP, usecols=['inchikey14', 'smiles', 'monoisotopic_mass', 'formula'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
smiles = dict(zip(pop['inchikey14'], pop['smiles']))
mass = dict(zip(pop['inchikey14'], pd.to_numeric(pop['monoisotopic_mass'], errors='coerce')))
formula = dict(zip(pop['inchikey14'], pop['formula']))

t = pd.read_parquet(TRUTH)
ik = t['inchikey14'].astype(str).unique()
print('stand-in truth molecules:', len(ik), '| with a pool mass:', sum(1 for k in ik if np.isfinite(mass.get(k, np.nan))))
ik = [k for k in ik if np.isfinite(mass.get(k, np.nan))]
m = np.array([mass[k] for k in ik])

# which truths are already inside the 710k pool (i.e. lookup-reachable at all)
in_pool = np.array([bool(k in smiles and isinstance(smiles[k], str) and len(smiles[k]) > 0) for k in ik])
print('truths with a usable SMILES in the pool:', int(in_pool.sum()), f'({in_pool.mean():.3f})')

n = len(ik)
partner = {nm: np.zeros(n, bool) for nm in OFFS}
pairs = 0
for a in range(n):
    for b in range(a + 1, n):
        dm = m[b] - m[a]
        for nm, off in OFFS.items():
            for sgn in (1, -1):
                if abs(dm - sgn * off) <= PPM * 1e-6 * max(m[a], m[b]):
                    partner[nm][a] = True
                    partner[nm][b] = True
                    pairs += 1
                    break

any_p = np.zeros(n, bool)
for v in partner.values():
    any_p |= v
print(f'\ndirected-related pairs (any offset, {PPM:g} ppm): {pairs}')
print(f'molecules with at least one series partner: {int(any_p.sum())} / {n} = {any_p.mean():.3f}')
print(f'  ... of which already in the pool (lookup-able anyway): {int((any_p & in_pool).sum())}')
print(f'  ... of which NOT in the pool (a genuine class-3 gain):  {int((any_p & ~in_pool).sum())}')
print('\nper-offset: how many molecules have a partner')
for nm, v in sorted(partner.items(), key=lambda kv: -kv[1].sum()):
    print(f'  {nm:26} {int(v.sum()):4}  ({v.mean():.3f})')

print('\nIf the pipeline answers rank 1 correctly for p of the partners, the reachable gain from propagation is')
print('roughly  n_partner_uncertain * p * (1 - 1/2) / 400  -- the partner already knows the structure.')
print('NOTE: overlap is not causality; two molecules can share a mass offset by coincidence.')
