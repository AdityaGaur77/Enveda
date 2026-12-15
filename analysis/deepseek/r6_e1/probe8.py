"""Board-side gate stats + the p531 swap-interaction check, saved to gate_stats.json."""
import collections, json, math, re, statistics
import pandas as pd
import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
src = open(f'{ROOT}/analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py', encoding='utf-8').read()
ns = {'math': math, 're': re, 'statistics': statistics}
exec(src[src.index('def _finite_number'):src.index('def e1_pool')], ns)

t = pd.read_parquet(f'{ROOT}/data/test.parquet',
                    columns=['molecule_id', 'spectrum_id', 'ionization_mode', 'adduct', 'collision_energy_ev'])
t['molecule_id'] = t.molecule_id.astype(str)
rows = []
for mid, g in t.groupby('molecule_id', sort=False):
    nvalid = sum(1 for r in g.to_dict('records') if ns['_condition'](r) is not None)
    rows.append((mid, nvalid))
ng = pd.Series([x[1] for x in rows])
out = {
    'test_molecules': len(rows),
    'molecules_ge1_group': int((ng >= 1).sum()),
    'molecules_ge2_groups': int((ng >= 2).sum()),
    'molecules_ge3_groups': int((ng >= 3).sum()),
    'groups_per_molecule_hist': ng.value_counts().sort_index().to_dict(),
    'mean_groups': float(ng.mean()),
}
print(json.dumps(out, indent=1))
json.dump(out, open(f'{ROOT}/analysis/deepseek/r6_e1/gate_stats.json', 'w'), indent=1)
