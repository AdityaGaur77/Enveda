import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']

def show(i, a=0, b=None):
    src = ''.join(cells[i]['source']).split('\n')
    b = b or len(src)
    print(f"\n===== cell {i} lines {a+1}-{b} =====")
    for j in range(a, min(b, len(src))):
        print(f"{j+1:4d}: {src[j]}")

# dedup block in cell 20
show(20, 180, 350)
# tautomer voting in cell 27
show(27, 110, 185)
# P5 metric identity cell 29
show(29, 20, 50)
# UNIQ cell 35 raw key use
show(35, 235, 310)
# figure cell 44/45
show(44, 0, 10)
