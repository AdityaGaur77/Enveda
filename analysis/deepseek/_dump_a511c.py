import json, sys, io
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

show(13, 185, 215)   # identity_map + metric_key load
show(27, 185, 300)   # extlib overlay: how candidates get added
