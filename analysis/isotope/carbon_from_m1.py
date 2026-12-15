"""Carbon count from the precursor isotope pattern kept in the MS2 peak list (2026-10-24; forum: NeckBeard).
Test spectra keep peaks up to precursor + 2 Da, so M0 (precursor) and M+1 (+1.00336) are often visible. Expected
I(M+1)/I(M0) ~ sum over elements n_e * a_e (13C 1.07%, 15N 0.364%, 17O 0.038%, 2H 0.0115%, 33S 0.79%).
On Enveda-180 timsTOF [M+H]+ spectra: coverage (both peaks visible, M0 >= MIN_M0 of base peak) and estimated vs true
carbon count.

python analysis/isotope/carbon_from_m1.py
"""
import re

import numpy as np
import pyarrow.parquet as pq

ROOT = r'C:/Users/adity/Downloads/Enveda'
D13, TOL, MIN_M0 = 1.003355, 0.01, 0.3
A = {'C': 0.0107, 'N': 0.00364, 'O': 0.00038, 'H': 0.000115, 'S': 0.0079}


def counts(form):
    return {e: int(n) if n else 1 for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', form)}


def main():
    t = pq.read_table(f'{ROOT}/data/train.parquet', columns=['ingest_lib', 'adduct', 'molecular_formula', 'precursor_mz',
                      'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'],
                      filters=[('ingest_lib', '=', 'enveda-180'), ('adduct', '=', '[M+H]+')]).to_pandas()
    t = t.sample(min(20000, len(t)), random_state=0)
    rows = []
    for r in t.itertuples():
        mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
        p = float(r.precursor_mz)
        i0 = it[np.abs(mz - p) < TOL]; i1 = it[np.abs(mz - (p + D13)) < TOL]
        if not len(i0) or i0.max() < MIN_M0 or not len(i1):
            rows.append(None); continue
        c = counts(r.molecular_formula)
        other = sum(A[e] * c.get(e, 0) for e in ('N', 'O', 'H', 'S'))
        rows.append((c.get('C', 0), (i1.max() / i0.max() - other) / A['C']))
    ok = [x for x in rows if x is not None]
    print('spectra', len(rows), '| usable (M0 >= 30% of base and M+1 seen)', len(ok), f'({len(ok) / len(rows):.0%})')
    nc = np.array([x[0] for x in ok], float); est = np.array([x[1] for x in ok], float)
    rel = (est - nc) / nc
    print(f'carbon estimate: median rel error {np.median(rel):+.3f} | IQR {np.percentile(rel, 25):+.3f}..{np.percentile(rel, 75):+.3f}'
          f' | |error| <= 25%: {np.mean(np.abs(rel) <= 0.25):.2f} | <= 3 carbons: {np.mean(np.abs(est - nc) <= 3):.2f}')
    for lo, hi in ((0, 15), (15, 25), (25, 40), (40, 200)):
        k = (nc >= lo) & (nc < hi)
        if k.any():
            print(f'  C {lo}-{hi}: n {k.sum()} | median |err| {np.median(np.abs(est[k] - nc[k])):.1f} carbons')


if __name__ == '__main__':
    main()
