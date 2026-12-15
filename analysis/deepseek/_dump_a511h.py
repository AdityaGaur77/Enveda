import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
src = ''.join(cells[40]['source']).split('\n')
print(f"cell 40 has {len(src)} lines; showing 180-330")
for j in range(179, min(len(src), 330)):
    print(f"{j+1:4d}: {src[j]}")
