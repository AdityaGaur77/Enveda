import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
needles = ['tautomer_aggregated_planar_voting(', 'submission_pre_e180x', 'to_csv(ROOT', "ROOT / 'submission.csv'",
           'ROOT =', 'INPUT =', 'NPX_LAM', '_P5_CAP =']
for n in needles:
    print(f"--- {n} ---")
    for i, c in enumerate(cells):
        src = ''.join(c['source'])
        start = 0
        while True:
            k = src.find(n, start)
            if k < 0:
                break
            ln = src[:k].count('\n') + 1
            line = src[src.rfind('\n', 0, k) + 1: src.find('\n', k)]
            print(f"  cell {i:2d} L{ln}: {line.strip()[:140]}")
            start = k + 1
