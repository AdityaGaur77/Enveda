import json, numpy as np, pandas as pd
src = open(r'C:\Users\adity\Downloads\Enveda\kaggle\p500\vcat_cell.py', encoding='utf-8').read()
g = {'__name__': 'vcat_test'}
exec(compile(src, 'vcat_cell.py', 'exec'), g)
cat = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat\vendor_catalog.parquet').sort_values('mass', kind='mergesort').reset_index(drop=True)
rows = json.load(open(r'C:\Users\adity\AppData\Local\Temp\opencode\np_rows.json'))
test = pd.DataFrame([{'molecule_id': r['inchikey14'], 'adduct': r['adduct'], 'precursor_mz': r['precursor_mz']} for r in rows])
smi2ik = {}
for r in cat.itertuples():
    smi2ik.setdefault(str(r.smiles), str(r.ik14))
n = len({r['inchikey14'] for r in rows})
plan = g['vc_plan'](cat, test, ppm=10.0)

def score(keep):
    rec = hit = r8 = 0
    for mid, ranked in plan.items():
        filt = [row for row in ranked if keep(row)]
        keys = [smi2ik.get(row[0]) for row in filt]
        if mid in keys:
            hit += 1
            pos = keys.index(mid) + 1
            r8 += pos <= 8
            rec += 1.0 / (pos + 1)
    return hit, r8, rec / n

for name, keep in [
    ('all', lambda r: True),
    ('not_in_train', lambda r: r[2] == 0),
    ('not_in_pool', lambda r: r[3] == 0),
    ('not_train_and_not_pool', lambda r: r[2] == 0 and r[3] == 0),
]:
    hit, r8, mrr = score(keep)
    print(f'{name:24} hit={hit:3}/{n} rank<=8={r8:3} MRR_if_catalog_only={mrr:.3f}')
