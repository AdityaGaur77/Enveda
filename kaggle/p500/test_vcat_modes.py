"""Self-checks + panel behaviour of every vcat mode (tail / novel / wide / promote)."""
import json
import numpy as np
import pandas as pd

src = open(r'C:\Users\adity\Downloads\Enveda\kaggle\p500\vcat_cell.py', encoding='utf-8').read()
g = {'__name__': 'vcat_test'}
exec(compile(src, 'vcat_cell.py', 'exec'), g)
print('self-checks passed')

cat = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat\vendor_catalog.parquet').sort_values('mass', kind='mergesort').reset_index(drop=True)
rows = json.load(open(r'C:\Users\adity\AppData\Local\Temp\opencode\np_rows.json'))
test = pd.DataFrame([{'molecule_id': r['inchikey14'], 'adduct': r['adduct'], 'precursor_mz': r['precursor_mz']} for r in rows])
smi2ik = {}
for r in cat.itertuples():
    smi2ik.setdefault(str(r.smiles), str(r.ik14))
mols = sorted({r['inchikey14'] for r in rows})
plan = g['vc_plan'](cat, test)
plan3 = g['vc_plan'](cat, test, subset='catalog:3')
print('plan molecules', len(plan), 'of', len(mols), '| catalog:3 plan molecules', len(plan3))

# synthetic incumbent: rank 1 = truth, ranks 2..25 = filler (so insertion/promotion mechanics are exercised)
lists = {m: [m] + ['F%d' % i for i in range(24)] for m in mols}
for mode, p in (('tail', plan), ('novel', plan), ('wide', plan), ('promote', plan), ('class3', plan3)):
    out, st = g['vc_apply'](lists, p, mode=mode)
    hit_tail = sum(1 for m, v in out.items() if m in v[5:])          # truth inside the inserted/dead region
    kept = sum(1 for m, v in out.items() if v[0] == m)               # rank-1 never damaged by an insertion
    print(f'{mode:8} changed={st["changed"]:4} inserted={st.get("inserted", 0):4} fired={st.get("fired", 0):3} '
          f'not_pool={st.get("inserted_not_pool", 0):3} truth_in_6_25={hit_tail:3} rank1_kept={kept:3} '
          f'moved5={st.get("moved_rank5", 0):3} moved2={st.get("moved_rank2", 0):3} maxrank={st["max_rank"]}')
# promotion arms on the panel: how often would they take over rank 1, and is the promoted candidate right?
for mode, p in (('promote', plan), ('class3', plan3)):
    out, st = g['vc_apply'](lists, p, mode=mode)
    right = sum(1 for m, v in out.items() if v[0] == m)
    print(f'{mode}: fires {st["fired"]} | rank1 still truth {right} of {len(mols)} | skipped', {k: v for k, v in st.items() if k.startswith('skipped') or k == 'with_plan'})
