import io
import json

p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
raw = io.open(p, encoding='utf-8', errors='replace').read()
print('raw bytes', len(raw), 'RUN_PIPELINE in raw:', raw.count('RUN_PIPELINE'))
nb = json.load(io.open(p, encoding='utf-8'))
print('cells', len(nb['cells']))
for ci, c in enumerate(nb['cells']):
    s = ''.join(c.get('source', []))
    if 'RUN_PIPELINE' in s or 'FROZEN_STAGE' in s or 'FROZEN_B64' in s:
        print(f'cell {ci} :: RUN_PIPELINE={s.count("RUN_PIPELINE")} FROZEN_STAGE={s.count("FROZEN_STAGE")} B64={len(s)}')
