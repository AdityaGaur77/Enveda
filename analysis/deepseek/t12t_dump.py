import json
nb = json.load(open('kaggle/p531r2w/casmi26-p531r2w.ipynb', encoding='utf8'))
print('cells', len(nb['cells']))
for i in (40, 41, 42):
    src = ''.join(nb['cells'][i]['source'])
    open(f'analysis/deepseek/work/t12t_c{i}.txt', 'w', encoding='utf8').write(src)
    print('--- cell', i, 'len', len(src))
