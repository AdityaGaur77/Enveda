import io
import json
import re
import sys

p = sys.argv[1] if len(sys.argv) > 1 else r'kaggle\a511-nist\casmi26-a511-nist.ipynb'
pat = re.compile(r'(ICE\+GL|ice_out|gl_out|n_mols_scored|GLACIER|ICEBERG|ice_site|ice_work)', re.I)
nb = json.load(io.open(p, encoding='utf-8', errors='replace'))
print('notebook', p, 'cells', len(nb.get('cells', [])))
for ci, cell in enumerate(nb.get('cells', [])):
    for oi, out in enumerate(cell.get('outputs') or []):
        txt = ''
        if out.get('text'):
            txt = ''.join(out['text']) if isinstance(out['text'], list) else str(out['text'])
        data = out.get('data') or {}
        if 'text/plain' in data:
            tp = data['text/plain']
            txt += ''.join(tp) if isinstance(tp, list) else str(tp)
        for ln in txt.split('\n'):
            if pat.search(ln):
                print(f'[c{ci}.o{oi}] {ln[:300]}')
