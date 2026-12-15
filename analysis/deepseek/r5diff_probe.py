import json, sys, hashlib
sys.stdout.reconfigure(encoding='utf-8')
paths = {
 'p524': r'C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb',
 'p531s': r'C:\Users\adity\Downloads\Enveda\kaggle\p531s\casmi26-p531s.ipynb',
 'p531m': r'C:\Users\adity\Downloads\Enveda\kaggle\p531m\casmi26-p531m.ipynb',
}
for k,p in paths.items():
    nb = json.load(open(p, encoding='utf-8'))
    cells = nb['cells']
    print('==', k, len(cells), 'cells')
    for i,c in enumerate(cells):
        s = ''.join(c['source'])
        h = hashlib.sha1(s.encode('utf-8')).hexdigest()[:10]
        first = s.strip().split('\n')[0][:100]
        print(f'{i:3d} {c["cell_type"]:8s} {len(s):7d} {h} {first}')
