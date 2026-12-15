"""Extract the pinned module sources (ranking.py, consensus.py, neural_scores.py) from the p514-kz cell 7."""
import ast
import json
import os
import re

P = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
OUT = r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/tta/modules'
os.makedirs(OUT, exist_ok=True)
nb = json.load(open(P, encoding='utf-8'))
src = ''.join(nb['cells'][7]['source'])
want = ['ranking.py', 'consensus.py', 'neural_scores.py']
for name in want:
    m = re.search(r"MODULES\[" + re.escape(repr(name)) + r"\]\s*=\s*", src)
    if not m:
        print('MISS', name)
        continue
    lit, end = ast.literal_eval(src[m.end():].split('\nMODULES[')[0].rstrip()), None
    open(os.path.join(OUT, name), 'w', encoding='utf-8').write(lit)
    print('wrote', name, len(lit), 'chars')
