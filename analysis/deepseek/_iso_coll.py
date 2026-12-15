import io
import json

nb = json.load(io.open(r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb', encoding='utf-8'))
for ci, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    for ln in ''.join(c['source']).splitlines():
        if 'collision' in ln:
            print(f'cell {ci}: {ln.strip()[:200]}')
