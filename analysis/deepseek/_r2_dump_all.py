import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
out = open(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\_r2_cells.txt', 'w', encoding='utf-8')
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source'])
    out.write(f"\n===== CELL {i} =====\n")
    for j, line in enumerate(src.split('\n')):
        out.write(f"{j+1:4d}: {line}\n")
out.close()
print('done')
