import json, pandas as pd
nrk = json.load(open('work/newranker/newranker_npfree.json'))
e = pd.read_parquet('work/out_v69-fair0/eng1_rows.parquet')
fc = [c for c in e.columns if c.startswith('f_')]
a = set(f'f_{c}' for c in nrk['features'])
print('json==dump feature set', a == set(fc), len(a), len(fc))
print('pop is a newranker feature?', 'pop' in nrk['features'])
print('pop-ish features:', [c for c in nrk['features'] if 'pop' in c])
