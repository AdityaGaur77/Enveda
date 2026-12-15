import json, re, sys

p = r"C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb"
nb = json.load(open(p, encoding="utf-8"))
cells = nb["cells"]
print("cells", len(cells))
for i, c in enumerate(cells):
    src = "".join(c["source"])
    head = src.strip().splitlines()[:2]
    print(f"--- {i} [{c['cell_type']}] {len(src)} chars | " + " / ".join(head)[:160])
