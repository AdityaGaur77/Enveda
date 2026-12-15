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
for ppm in (8, 12, 15, 20, 30):
    plan = g['vc_plan'](cat, test, ppm=ppm)
    rec = 0.0; hit = 0; sizes = []; r8 = 0
    for mid, ranked in plan.items():
        sizes.append(len(ranked))
        keys = [smi2ik.get(s) for s, *_ in ranked]
        if mid in keys:
            hit += 1
            pos = keys.index(mid) + 1
            r8 += pos <= 8
            rec += 1.0 / (pos + 1)
    print(f'ppm={ppm:3} hit={hit}/{n} med_size={int(np.median(sizes))} p90={int(np.percentile(sizes,90))} max={max(sizes)} '
          f'rank<=8={r8} expected_MRR_from_insert={rec/n:.3f}')
