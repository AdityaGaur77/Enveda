import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def cells(p):
    nb = json.loads(Path(p).read_text(encoding='utf-8'))
    return [''.join(c.get('source', '')) for c in nb['cells']]


NB = {'kz': 'kaggle/p514-kz/casmi26-p514-kz.ipynb',
      'p487': 'kaggle/p487/casmi26-p487.ipynb',
      'nn480': 'kaggle/nn480/casmi26-nn480.ipynb'}
C = {k: cells(v) for k, v in NB.items()}

# where is FROZEN_B64 defined?
for k, cs in C.items():
    for i, s in enumerate(cs):
        if 'FROZEN_B64' in s:
            m = re.search(r'FROZEN_B64\s*=\s*', s)
            print(f'{k}: FROZEN_B64 in cell {i} (len {len(s)}) at char {m.start() if m else -1}')

print()
# neural ensemble weights / checkpoint lists
for k, cs in C.items():
    for i, s in enumerate(cs):
        for pat in ('0.125', '_NNET_ARM', 'NNET_LAM', 'VT2_W', 'ENSEMBLE', 'ensemble'):
            for m in re.finditer(re.escape(pat), s):
                a = max(0, m.start() - 120)
                print(f'{k}[{i}] {pat!r}: ...{s[a:m.start()+160].replace(chr(10)," | ")}...')
                break
