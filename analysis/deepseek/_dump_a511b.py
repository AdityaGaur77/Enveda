import json, re, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']

def show(i, a=0, b=None):
    src = ''.join(cells[i]['source']).split('\n')
    b = b or len(src)
    print(f"\n===== cell {i} lines {a+1}-{b}/{len(src)} =====")
    for j in range(a, min(b, len(src))):
        print(f"{j+1:4d}: {src[j]}")

show(42, 0, 72)          # layer order
# find identity_map definition
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    for m in re.finditer(r'.*identity_map.*', src):
        ln = src[:m.start()].count('\n') + 1
        print(f"\n[identity_map hit] cell {i} line {ln}: {m.group(0).strip()[:160]}")
for i, c in enumerate(cells):
    src = ''.join(c['source'])
    for m in re.finditer(r'.*metric_key.*', src):
        ln = src[:m.start()].count('\n') + 1
        print(f"[metric_key hit] cell {i} line {ln}: {m.group(0).strip()[:160]}")
