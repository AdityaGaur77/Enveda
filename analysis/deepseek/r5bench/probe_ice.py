"""2-molecule ICEBERG smoke: price the CPU cost per molecule and verify the runner works locally."""
import json
import os
import sys
import time

import pandas as pd

REPO = r'C:\Users\adity\Downloads\Enveda'
sys.path.insert(0, os.path.join(REPO, 'ext', 'ahmedberatozer__casmi26-iceberg'))
sys.path.insert(0, r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5bench')
import r5bench_base as B  # noqa: E402
from fuse import build_ice_input, ice_candidates, run_ice  # noqa: E402

PKG = os.path.join(REPO, 'ext', 'ahmedberatozer__casmi26-iceberg')
bench = B.load_bench()
formula, _key = B.chem()
cands_by_mid = {}
rows = []
for m in bench[:2]:
    smis = [c['smiles'] for c in m['cands'][:25]]
    forms = [formula(s) for s in smis]
    ic = ice_candidates(smis, forms, top_n=25)
    if ic:
        cands_by_mid[m['mid']] = ic
    for sp in m['spectra']:
        rows.append(dict(molecule_id=m['mid'],
                         ms2_mzs=[float(x) for x in sp['mz']],
                         ms2_normalized_intensities=[float(x) for x in sp['it']],
                         precursor_mz=float(sp['prec']),
                         adduct=str(sp.get('adduct') or ''),
                         ionization_mode=str(sp.get('mode') or ''),
                         instrument_type=str(sp.get('instrument') or ''),
                         collision_energy_ev=sp.get('ce_ev'),
                         collision_energy_orig=None, collision_energy_orig_units=None))
print('ice candidate mols:', {k: len(v) for k, v in cands_by_mid.items()}, flush=True)
test_df = pd.DataFrame(rows)
items = build_ice_input(test_df, cands_by_mid, covered_only=False)
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ice_smoke')
t0 = time.time()
res = run_ice(PKG, items, workdir=out_dir, device='cpu', budget_s=1200.0,
              site='none', extra_args=('--any-rdkit',))
print(f'wall {time.time()-t0:.0f}s', flush=True)
n_scored = {mid: sum(1 for v in d.values() if v is not None) for mid, d in res.items() if isinstance(d, dict)}
print('scores per mol:', n_scored, flush=True)
for mid, d in res.items():
    if isinstance(d, dict):
        vals = [v for v in d.values() if v is not None]
        if vals:
            print(mid, 'range', min(vals), max(vals), flush=True)
