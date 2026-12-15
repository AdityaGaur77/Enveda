"""Dump saved outputs of a notebook cell (text/stream only), encoding-safe."""
import json, sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
sel = set()
for a in sys.argv[2:]:
    for part in a.split(','):
        if part.strip():
            sel.add(int(part))
for i, c in enumerate(nb['cells']):
    if sel and i not in sel:
        continue
    outs = c.get('outputs') or []
    if not outs:
        continue
    print(f'=== cell {i} ({c["cell_type"]}) {len(outs)} outputs ===')
    for o in outs:
        t = o.get('output_type')
        if t == 'stream':
            txt = ''.join(o.get('text', []))
            print(f'--- stream[{o.get("name")}] {len(txt)} chars')
            print(txt[:6000])
        elif t in ('execute_result', 'display_data'):
            d = o.get('data', {})
            if 'text/plain' in d:
                txt = ''.join(d['text/plain'])
                print(f'--- {t} text/plain {len(txt)} chars')
                print(txt[:3000])
            else:
                print(f'--- {t} keys={list(d)}')
        elif t == 'error':
            print(f'--- ERROR {o.get("ename")}: {o.get("evalue")}')
