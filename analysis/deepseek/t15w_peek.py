import json, io, sys
p = r'C:\Users\adity\Downloads\Enveda\kaggle\p531wcap\casmi26-p531wcap.ipynb'
nb = json.load(io.open(p, encoding='utf-8'))
ci = int(sys.argv[1]) if len(sys.argv) > 1 else 37
s = ''.join(nb['cells'][ci].get('source', []))
print('CELL', ci, 'len', len(s))
print(s[:1500])
