import json, re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    for m in re.finditer(r'.*(tautomer_aggregated_planar_voting|_P5_CAP\s*=|submission_pre_e180x|submission\.csv|NPX_LAM\s*=|ROOT\s*=|INPUT\s*=).*', src):
        ln = src[:m.start()].count('\n') + 1
        print(f"cell {i:2d} L{ln}: {m.group(0).strip()[:150]}")
