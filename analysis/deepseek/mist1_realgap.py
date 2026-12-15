"""Measure the real head gap on the 12 visible test lists (the same lists the p492-mist smoke and the hidden run saw).

Reproduces the deployed cell's scoring exactly (same feat.py, same mist_ft_best.pt, same Bernoulli log-likelihood,
same adduct/mode filter, <= 8 spectra) on work/mist_cell_test/submission_pre_mist.csv, and reports for each list:
  - the leader's ll vs the best of the other candidates, in nats and in within-list sd units,
  - the number of candidates whose ll beats the leader, and by how much.
The promotion rule can only fire where the best challenger beats the leader, so this bounds its fire rate on real lists.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'frigid'))
import eval_ft as E  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

MAX_SPEC = 8
sub = pd.read_csv(f'{ROOT}/work/mist_cell_test/submission_pre_mist.csv', dtype=str, keep_default_na=False)
te = pd.read_parquet(f'{ROOT}/data/test.parquet',
                     columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode'])
te = te[(te.ionization_mode.astype(str).str.lower() == 'positive') & te.adduct.isin(set(E.F.ADDUCT))]
specs = {str(m): list(g.head(MAX_SPEC).rename(columns={'ms2_mzs': 'mz', 'ms2_normalized_intensities': 'it'})
                      .itertuples()) for m, g in te.groupby('molecule_id')}
model = E.load(f'{ROOT}/work/mist_ft_out/mist_ft_best.pt')
rows = []
for mid, s in zip(sub.molecule_id.astype(str), sub.smiles):
    lst = [x for x in s.split(';') if x]
    if len(lst) < 2 or mid not in specs:
        continue
    pf = {}
    ll = []
    for c in lst:
        mol = Chem.MolFromSmiles(c)
        fo = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None
        if fo is not None and fo not in pf:
            try:
                pf[fo] = E.predict(model, fo, specs[mid], 20)
            except Exception:
                pf[fo] = None
        p = pf.get(fo)
        if p is None:
            ll.append(np.nan)
            continue
        b = E.GEN.GetFingerprintAsNumPy(mol).astype(bool)
        ll.append(float(np.log(np.clip(p[b], 1e-6, 1)).sum() + np.log(np.clip(1 - p[~b], 1e-6, 1)).sum()))
    ll = np.asarray(ll, float)
    if np.isnan(ll).all():
        continue
    ll = np.where(np.isnan(ll), np.nanmin(ll), ll)
    sd = float(ll.std()) + 1e-9
    gap = (ll.max() - ll[0]) / sd          # >0 means some candidate beats the leader
    rows.append(dict(mid=mid, n=len(lst), n_formulas=len(pf), leader_ll=round(float(ll[0]), 1),
                     best_ll=round(float(ll.max()), 1), gap_nats=round(float(ll.max() - ll[0]), 1),
                     gap_sd=round(gap, 2), n_beating=int((ll > ll[0]).sum()),
                     leader_is_max=bool(ll[0] >= ll.max() - 1e-9)))
out = {'lists': rows, 'n': len(rows),
       'leader_is_max': int(sum(r['leader_is_max'] for r in rows)),
       'lists_with_challenger_gt_1sd': int(sum(r['gap_sd'] > 1.0 for r in rows)),
       'lists_with_challenger_gt_2sd': int(sum(r['gap_sd'] > 2.0 for r in rows)),
       'median_gap_nats': round(float(np.median([r['gap_nats'] for r in rows])), 1),
       'median_gap_sd': round(float(np.median([r['gap_sd'] for r in rows])), 2)}
json.dump(out, open(f'{ROOT}/analysis/deepseek/mist1_realgap.json', 'w'), indent=1)
for r in rows:
    print(r)
print({k: v for k, v in out.items() if k != 'lists'})
