import re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
t = open(r'C:\Users\adity\Downloads\Enveda\ref_notebooks\dec_vt_core.py', encoding='utf-8', errors='replace').read()
lines = t.split('\n')
for pat in ('score_key', 'tower_keys', 'import chem', 'chem.', 'pool_keys'):
    print(f"===== {pat} =====")
    for m in re.finditer(re.escape(pat), t):
        ln = t[:m.start()].count('\n') + 1
        a = t.rfind('\n', 0, m.start()) + 1
        b = t.find('\n', m.start())
        print(f"  L{ln}: {t[a:b].strip()[:170]}")
    print()
# also search the a511 notebook cells for score_key definition (may be in cell 53's embedded files)
import json
nb = json.load(open(r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb', encoding='utf-8'))
for i, c in enumerate(nb['cells']):
    s = ''.join(c['source'])
    for m in re.finditer(re.escape('score_key'), s):
        ln = s[:m.start()].count('\n') + 1
        a = s.rfind('\n', 0, m.start()) + 1
        b = s.find('\n', m.start())
        print(f"NB cell {i:2d} L{ln}: {s[a:b].strip()[:170]}")
