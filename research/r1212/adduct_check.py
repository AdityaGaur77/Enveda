"""Do stated adducts match the true formula on Enveda timsTOF (enveda-180) train spectra, the hidden test's instrument?
ppm = (precursor_mz - (M(formula) + adduct shift)) / that * 1e6. Also tests the alternative readings that keep a whole
list wrong: true [M+Na]+ labelled [M+H]+, true [M+NH4]+ labelled [M+H]+, water-loss ion, true formate labelled [M-H]-."""
import re, numpy as np, pandas as pd
MO = dict(C=12.0, H=1.00782503207, N=14.0030740048, O=15.99491461956, S=31.97207100, P=30.97376163, F=18.99840322,
          Cl=34.96885268, Br=78.9183371, I=126.904473, Si=27.9769265325, B=11.0093054, Se=79.9165213, Na=22.9897692809, K=38.96370668)
E = 0.00054857990946; HP = MO['H'] - E
def mass(f):
    m = 0.
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if el not in MO: return np.nan
        m += MO[el] * (int(n) if n else 1)
    return m
SH = {'[M+H]+': HP, '[M+Na]+': MO['Na'] - E, '[M+NH4]+': MO['N'] + 4 * MO['H'] - E, '[M-H]-': -HP, '[M+K]+': MO['K'] - E,
      '[M+H-H2O]+': HP - 2 * MO['H'] - MO['O'], '[M+CH2O2-H]-': MO['C'] + 2 * MO['H'] + 2 * MO['O'] - HP, '[M-H2O+H]+': HP - 2 * MO['H'] - MO['O']}
t = pd.read_parquet('data/train.parquet', columns=['ingest_lib', 'molecular_formula', 'adduct', 'precursor_mz', 'precursor_error_ppm', 'instrument_type', 'inchikey14'])
t['M'] = t.molecular_formula.map(mass)
for lib, g in [('enveda-180', t[t.ingest_lib.str.contains('enveda', case=False, na=False)]), ('all', t)]:
    print(f'\n== {lib}: {len(g)} spectra, {g.inchikey14.nunique()} molecules; adducts', g.adduct.value_counts().head(6).to_dict())
    g = g[g.adduct.isin(SH)]
    ppm = (g.precursor_mz - (g.M + g.adduct.map(SH))) / g.precursor_mz * 1e6
    print(' stated-adduct |ppm| quantiles 50/90/99/99.9:', np.nanquantile(ppm.abs(), [.5, .9, .99, .999]).round(2), ' share > 10 ppm', round(float((ppm.abs() > 10).mean()), 4))
    bad = g[ppm.abs() > 10]
    alt = {}
    for nm, s in SH.items():
        p2 = (bad.precursor_mz - (bad.M + s)) / bad.precursor_mz * 1e6
        alt[nm] = int((p2.abs() <= 10).sum())
    print(' of the >10 ppm rows, explained by another adduct:', alt)
    print(' precursor_error_ppm column (provider) quantiles:', np.nanquantile(g.precursor_error_ppm.abs(), [.5, .9, .99]).round(2) if g.precursor_error_ppm.notna().any() else 'none')
    print(' exact theoretical precursor (|ppm| < 0.05):', round(float((ppm.abs() < .05).mean()), 3))
