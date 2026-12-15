import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
src = ''.join(cells[40]['source']).split('\n')
# find write/submission lines
for j, ln in enumerate(src):
    if any(t in ln for t in ('submission', 'write', 'to_csv', 'reorder', 'replace', 'snap')):
        print(f"{j+1:4d}: {ln.strip()[:170]}")
