"""Answer: does the a511-nist run actually reach the frozen GLACIER/ICEBERG stage 41,
and what happens when the simulator datasets are absent?"""
import io
import json
import re

ROOT = r'C:\Users\adity\Downloads\Enveda'

# 1. the outer notebook: FROZEN_STAGE map + how missing mounts degrade
p = ROOT + r'\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(io.open(p, encoding='utf-8'))
src = ''.join(nb['cells'][13]['source'])
print('=' * 88)
print('a511-nist cell 13 lines mentioning the stage map / guard')
for i, ln in enumerate(src.split('\n'), 1):
    if re.search(r'FROZEN_STAGE|41:|not attached|simulator|ice_runner|gl_runner', ln):
        print(f'{i:>4}: {ln[:200]}')

# 2. the frozen inner notebook: stage 41 body
p2 = ROOT + r'\analysis\deepseek\frozen_decoded.py'
nb2 = json.load(io.open(p2, encoding='utf-8', errors='replace'))
print('=' * 88)
print('frozen notebook cells', len(nb2['cells']))
for ci in (26, 27, 41):
    s = ''.join(nb2['cells'][ci].get('source', []))
    print('-' * 88)
    print(f'CELL {ci} (first 60 lines)')
    for i, ln in enumerate(s.split('\n'), 1):
        if i > 60:
            break
        print(f'{i:>4}: {ln[:190]}')
