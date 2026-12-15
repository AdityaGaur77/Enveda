import json
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.load(open(p, encoding='utf-8'))
for ci in (7, 8, 9, 10):
    src = ''.join(nb['cells'][ci]['source'])
    lines = src.splitlines()
    for ln, line in enumerate(lines):
        if any(k in line for k in ('sha256', 'neural_scores.py"', 'def materialise_sources', 'MODULES = ', 'MODULES[', 'def run_stage')):
            print(f'cell {ci} line {ln}: {line[:180]!r}')
print('--- cell 9 head ---')
src9 = ''.join(nb['cells'][9]['source'])
for ln, line in enumerate(src9.splitlines()[:60]):
    print(ln, line[:170])
