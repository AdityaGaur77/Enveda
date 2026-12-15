import json, pathlib
for d, idxs in [('p524sp', [40, 41]), ('p524', [44])]:
    ip = sorted((pathlib.Path('kaggle')/d).glob('*.ipynb'))[0]
    nb = json.loads(ip.read_text(encoding='utf-8', errors='replace'))
    for i in idxs:
        src = ''.join(nb['cells'][i].get('source', []))
        pathlib.Path(f'analysis/deepseek/_d_{d}_c{i}.txt').write_text(src, encoding='utf-8')
        print(d, i, len(src))
        print(src[:1500])
        print('-----')
