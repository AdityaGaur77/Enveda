import json, re
from pathlib import Path
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb").read_text(encoding="utf-8"))
cells = nb["cells"]
print("total cells", len(cells))
for i, c in enumerate(cells):
    src = "".join(c["source"])
    head = src.strip().split("\n")[0][:110] if src.strip() else ""
    flag = ""
    for pat in ("N-1c", "N1c", "neighbour", "neighbor", "n1c", "nlc", "NLC"):
        if pat in src:
            flag += pat + " "
    print(f"{i:3d} {c['cell_type']:8s} {len(src):6d} {flag:20s} {head}")
