"""Clean rebuild of the Enveda-public-annotation analysis.

Facts established by r12_ac_masscheck.py:
  * PEPMASS (feature table) = NEUTRAL mass M;  query_mz (libIdent) = ion m/z.
  * library_mz = ion m/z of the library precursor; library_SMILES is the matching structure.
  * FEATURE_ID is NOT unique across the pos/neg tables -> never join on it; join on query_mz.

Rebuild:
  1. per-mode adduct for every libIdent row, from the feature table's ADDUCT string at query_scan
     (mode-specific lookup, keep duplicates as a list).
  2. query neutral mass, library neutral mass (from SMILES exact mass).
  3. For every test molecule: does a public QUERY feature with the same neutral mass exist?
     If yes, what structure was assigned to it (and by which library, and with what cosine)?
  4. Null: random feature subsets of the same size.
"""
import csv, gzip, pathlib, collections, json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'
PROTON = 1.007276

AD_DELTA = {
    '[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
    '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402,
}

def parse_addduct(s):
    if not s:
        return None
    s = s.strip()
    if s.startswith('ION='):
        s = s[4:]
    return s if s in AD_DELTA else None

def mw(s):
    m = Chem.MolFromSmiles(s)
    return None if m is None else Descriptors.ExactMolWt(m)

# ---- feature tables, mode-specific, keep duplicates
feat_rows = []
for tag, fn in (('positive', 'relaxed_pos.csv.gz'), ('negative', 'relaxed_neg.csv.gz')):
    with gzip.open(AC / fn, 'rt', encoding='utf8', errors='replace') as f:
        rd = csv.DictReader(f)
        for r in rd:
            feat_rows.append((tag, int(r['FEATURE_ID']), float(r['PEPMASS']), r['ADDUCT'], r.get('RT', '')))
feat = pd.DataFrame(feat_rows, columns=['mode', 'FEATURE_ID', 'PEPMASS', 'ADDUCT', 'RT'])
print('features', len(feat))
# mode-specific feature-id -> rows
feat_by_mode = {m: g.reset_index(drop=True) for m, g in feat.groupby('mode')}
for m, g in feat_by_mode.items():
    ids = g.FEATURE_ID.values
    print(f'  {m}: n={len(g)} unique FEATURE_ID={len(np.unique(ids))} id range {ids.min()}..{ids.max()}')

# ---- libIdent rows with resolved adduct
smeta = {}
with (AC / 'spectra_metadata.tsv').open(encoding='utf8', errors='replace') as f:
    for r in csv.DictReader(f, delimiter='\t'):
        smeta[r['row_uid']] = r['normalized_smiles']

LI = []
for fn, mode in (('libIdent_pos.tsv', 'positive'), ('libIdent_neg.tsv', 'negative')):
    with (AC / fn).open(encoding='utf8', errors='replace') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            qs = int(r['query_scan'])
            g = feat_by_mode[mode]
            sub = g[g.FEATURE_ID == qs]
            add = None
            if len(sub):
                for a in sub.ADDUCT:
                    pa = parse_addduct(a)
                    if pa:
                        add = pa
                        break
            qmz = float(r['query_mz'])
            qn = qmz - AD_DELTA[add] if add else None
            smi = r['library_SMILES']
            src = 'library_smiles'
            if not smi:
                nm = r['library_compound_name']
                if nm in smeta:
                    smi = smeta[nm]; src = 'ometa_uid'
                else:
                    src = 'unresolved'
            lm = mw(smi) if smi else None
            LI.append(dict(mode=mode, fid=qs, qmz=qmz, qn=qn, add=add, lib=r['library_name'],
                           cos=float(r['cosine']), name=r['library_compound_name'],
                           smi=smi, lib_mw=lm, src=src))
LI = pd.DataFrame(LI)
print('\nlibIdent rows', len(LI), 'with query neutral mass:', LI.qn.notna().sum())
print('sources:', LI.src.value_counts().to_dict())

# sanity: query neutral mass should equal PEPMASS of the feature
chk = []
for _, r in LI.dropna(subset=['qn']).iterrows():
    g = feat_by_mode[r['mode']]
    sub = g[g.FEATURE_ID == r['fid']]
    if len(sub):
        chk.append(abs(sub.PEPMASS.values[0] - r['qn']))
chk = np.array(chk)
print(f'sanity |PEPMASS - query neutral|: median {np.median(chk):.4f} frac<0.002 {np.mean(chk<0.002):.3f}')

# library structure mass vs query neutral mass (is the identification mass-consistent?)
m1 = LI.dropna(subset=['qn', 'lib_mw'])
ppm_lib = (m1.lib_mw - m1.qn).abs() / m1.qn * 1e6
print(f'library structure vs query neutral: median {ppm_lib.median():.1f} ppm, frac<10ppm {np.mean(ppm_lib<10):.3f}')

LI.to_parquet(AC / 'libident_resolved.parquet', index=False)

# ---- test molecules
te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
te['delta'] = te.adduct.map(AD_DELTA)
te['nm'] = te.precursor_mz - te.delta
te_mol = te.groupby('molecule_id').agg(nm=('nm', 'median'), mode=('ionization_mode', 'first'),
                                       adducts=('adduct', lambda s: ','.join(sorted(set(s))))).reset_index()
tm = te_mol.nm.values

# ALL public query features (neutral mass) for the null
all_feat_qn = feat.PEPMASS.values
def cover(masses, tol=10):
    lo = np.searchsorted(masses, tm * (1 - tol * 1e-6))
    hi = np.searchsorted(masses, tm * (1 + tol * 1e-6))
    return lo, hi

# identified query features (neutral mass) and mass-consistent ones
ident = LI.dropna(subset=['qn'])
qm_all = np.sort(ident.qn.values)
qm_cons = np.sort(ident[ident.lib_mw.notna() &
                        ((ident.lib_mw - ident.qn).abs() / ident.qn * 1e6 < 10)].qn.values)
print(f'\nidentified query features: {len(ident)} (unique masses {len(np.unique(ident.qn))})')
print(f'  of which the assigned structure is mass-consistent (<10 ppm): {len(qm_cons)} features')

rng = np.random.default_rng(0)
for name, obs_masses in (('all identified features', qm_all), ('mass-consistent identified features', qm_cons)):
    lo, hi = cover(obs_masses)
    obs = int((hi > lo).sum())
    nulls = []
    for _ in range(500):
        idx = rng.choice(len(all_feat_qn), size=len(obs_masses), replace=False)
        sub = np.sort(all_feat_qn[idx])
        l2, h2 = cover(sub)
        nulls.append(int((h2 > l2).sum()))
    nulls = np.array(nulls)
    z = (obs - nulls.mean()) / (nulls.std() or 1)
    print(f'\n{name}: test molecules covered = {obs}/400 = {obs/400:.3f}; null {nulls.mean():.1f}+/-{nulls.std():.1f} '
          f'z={z:.1f} p={(nulls>=obs).mean():.4f}')

# ---- per test molecule: best mass-consistent assignment
rows = []
for mid, x, mode, adducts in zip(te_mol.molecule_id, tm, te_mol['mode'], te_mol.adducts):
    lo = np.searchsorted(qm_all, x * (1 - 10e-6)); hi = np.searchsorted(qm_all, x * (1 + 10e-6))
    cand = ident.iloc[lo:hi] if hi > lo else ident.iloc[0:0]
    cand = cand[(cand.lib_mw.notna()) & (((cand.lib_mw - x).abs() / x * 1e6) < 10)]
    if not len(cand):
        continue
    cand = cand.sort_values('cos', ascending=False)
    b = cand.iloc[0]
    rows.append(dict(molecule_id=mid, nm=x, mode=mode, adducts=adducts, n=len(cand),
                     lib=b.lib, cos=b.cos, name=b.name, smi=b.smi, lib_mw=b.lib_mw,
                     k14=None, src=b.src))
D = pd.DataFrame(rows)
print(f'\ntest molecules with a MASS-CONSISTENT public annotation: {len(D)}/400')
if len(D):
    D['ppm'] = (D.lib_mw - D.nm).abs() / D.nm * 1e6
    print(D[['molecule_id', 'nm', 'mode', 'lib', 'cos', 'ppm', 'name']].to_string(index=False))
D.to_csv(AC / 'test_massconsistent_annotations.csv', index=False)
