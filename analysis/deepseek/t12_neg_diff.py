import json, sys
from pathlib import Path
import difflib

def cell41(nb):
    j = json.load(open(nb, encoding='utf-8'))
    return ''.join(j['cells'][41]['source'])

base = cell41('kaggle/p531r2b/casmi26-p531r2b.ipynb')
for name in sys.argv[1:]:
    p = Path('kaggle')/name/f'casmi26-{name}.ipynb'
    if not p.exists():
        cands = list((Path('kaggle')/name).glob('*.ipynb'))
        if not cands:
            print(name, 'NO NB'); continue
        p = cands[0]
    t = cell41(p)
    d = [l for l in difflib.unified_diff(base.split('\n'), t.split('\n'), lineterm='', n=0)
         if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))]
    print('=====', name, 'lines', len(t))
    for l in d[:40]:
        print('  ', l)
