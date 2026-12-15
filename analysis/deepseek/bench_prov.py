"""Provenance of the local ICE/GL bench inputs used for the CPU timing numbers."""
import json
from pathlib import Path

b = Path('work/isobench/bench.json')
if b.is_file():
    j = json.loads(b.read_text(encoding='utf-8'))
    if isinstance(j, dict):
        print('bench.json keys:', sorted(j)[:20])
        for k in ('source', 'provenance', 'n_mols', 'n_molecules', 'molecules', 'dataset'):
            if k in j:
                v = j[k]
                print(f'  {k}: {str(v)[:200]}')
    elif isinstance(j, list):
        print('bench.json list len', len(j), 'first:', str(j[0])[:300])

for p in ('work/isobench/ice/ice_in_env.json', 'work/isobench/ice/ice_in.json'):
    f = Path(p)
    if not f.is_file():
        continue
    j = json.loads(f.read_text(encoding='utf-8'))
    print(f'\n{p}: {len(j)} items; first mid={j[0].get("mid")} cands={len(j[0].get("cands", []))} spectra={len(j[0].get("spectra", []))}')
    print('  sample smiles:', (j[0].get('cands') or [''])[:3])
