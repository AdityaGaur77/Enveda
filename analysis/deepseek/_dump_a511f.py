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

# E180X core: does it replace entries?
show(37, 125, 200)
# FR 3-25: reorder or add?
src31 = ''.join(cells[31]['source'])[:800]
print("\n===== cell 31 head =====")
print(src31)
src30 = ''.join(cells[30]['source'])[:800]
print("\n===== cell 30 head =====")
print(src30)
