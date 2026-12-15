"""Dump notebook cell index + first line, and any outputs containing timing keywords."""
import json, re, sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else r'(\bs\b|min|wall|timing|DONE|elapsed)', re.I)
print('cells', len(nb['cells']))
for i, c in enumerate(nb['cells']):
    src = ''.join(c.get('source', []))
    head = src.strip().splitlines()[0][:140] if src.strip() else ''
    print(f'--- [{i}] {c["cell_type"]} {len(src)} chars :: {head}')
    if c['cell_type'] != 'code':
        continue
    for o in c.get('outputs', []):
        txt = ''
        if o.get('output_type') == 'stream':
            txt = ''.join(o.get('text', []))
        elif 'data' in o:
            txt = ''.join(o['data'].get('text/plain', []))
        elif o.get('output_type') == 'error':
            txt = o.get('ename', '') + ': ' + o.get('evalue', '')
        hits = [ln for ln in txt.splitlines() if pat.search(ln)]
        if hits:
            print(f'    OUTPUT ({o.get("output_type")}):')
            for ln in hits[:40]:
                print('      ' + ln[:300])
