import json
p = r'C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.load(open(p, encoding='utf-8'))
out = []
for ci in (7, 8, 9, 10):
    src = ''.join(nb['cells'][ci]['source'])
    out.append(f'### cell {ci} len {len(src)}')
    for ln, line in enumerate(src.splitlines()):
        if 'MODULES[' in line or 'rank1' in line or 'rrf_order' in line or 'leader_safe' in line:
            out.append(f'  {ln}: {line[:180]!r}')
open(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/tta/nb_modules.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('\n'.join(out)[:6000])
