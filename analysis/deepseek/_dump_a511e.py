import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
src = ''.join(cells[29]['source']).split('\n')
print(f"===== cell 29 lines 50-{len(src)} =====")
for j in range(49, len(src)):
    print(f"{j+1:4d}: {src[j]}")
