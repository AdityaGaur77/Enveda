"""Scratch probe 3: pubchem_candidates / main_candidates schema, results jsons. Not a deliverable."""
import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-natural-product-panel-benchmark')

pc = pd.read_parquet(os.path.join(D, 'pubchem_candidates.parquet'))
print('pubchem_candidates', len(pc), 'cols', list(pc.columns))
print(pc.dtypes.to_string())
print(pc.head(2).to_string()[:1500])
print()

mc = pd.read_parquet(os.path.join(D, 'main_candidates.parquet'))
print('main_candidates', len(mc), 'cols', list(mc.columns))
print(mc.dtypes.to_string())
print(mc.head(3).to_string()[:2000])
print()

for f in ('results_main_channel.json', 'results_fingerprint_seen_unseen.json'):
    j = json.load(open(os.path.join(D, f)))
    print('==', f)
    print(json.dumps(j, indent=1)[:2500])
