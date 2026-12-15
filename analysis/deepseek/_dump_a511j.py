import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb'
nb = json.load(open(p, encoding='utf-8'))
cells = nb['cells']
src = ''.join(cells[53]['source']).split('\n')
print(f"cell 53 [{cells[53]['cell_type']}] {len(src)} lines")
for j, ln in enumerate(src[:80]):
    print(f"{j+1:4d}: {ln[:170]}")
# any writes to submission.csv in cells 41-54?
print("\n-- mutation scan cells 41-54 --")
for i in range(41, len(cells)):
    s = ''.join(cells[i]['source'])
    for t in ("to_csv", "os.replace", "writer.writerow", "shutil.copy", "write_bytes"):
        k = s.find(t)
        if k >= 0:
            ln = s[:k].count('\n') + 1
            line = s[s.rfind('\n', 0, k) + 1: s.find('\n', k)]
            print(f"cell {i:2d} L{ln} [{t}]: {line.strip()[:150]}")
