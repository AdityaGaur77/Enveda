"""Provenance of the 191-molecule bench set used for the CPU ICEBERG timing."""
import json
from collections import Counter
from pathlib import Path

for p in ('work/isobench/ice/ice_in_env.json', 'work/isobench/ice/ice_in.json'):
    f = Path(p)
    if not f.is_file():
        print(p, 'missing')
        continue
    j = json.loads(f.read_text(encoding='utf-8'))
    pref = Counter(str(it.get('mid', '')).split(':')[0] for it in j)
    print(f'{p}: {len(j)} molecules, sources: {dict(pref)}')
    print(f'   candidates total {sum(len(it.get("cands", [])) for it in j)}')

meta = Path('work/isobench/ice/ice_out_env.json.meta.json')
if meta.is_file():
    m = json.loads(meta.read_text(encoding='utf-8'))
    keys = ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_pred', 't_pred', 'pred_per_s', 'seconds', 'device', 'torch')
    print('\nmeta:', {k: m.get(k) for k in keys if k in m})
    print('log_tail:', str(m.get('log_tail'))[:300])
