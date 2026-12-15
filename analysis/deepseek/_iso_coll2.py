import io
import json

nb = json.load(io.open(r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb', encoding='utf-8'))
srcs = {}
for ci in (12, 14, 17, 35):
    srcs[ci] = ''.join(nb['cells'][ci]['source'])
for ci, s in srcs.items():
    lines = s.splitlines()
    for i, ln in enumerate(lines):
        if 'collision' in ln or 'ce = r.' in ln:
            print(f'--- cell {ci} line {i}')
            for j in range(max(0, i - 4), min(len(lines), i + 8)):
                print('   ', lines[j][:180])
