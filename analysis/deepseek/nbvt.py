import json, re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
lines = src.splitlines()
for pat in ["pubchem", "EXTRA", "VT_CFG", "pc_ik14", "pc_mass"]:
    print("=" * 30, pat)
    for i, l in enumerate(lines):
        if re.search(pat, l, re.I):
            print(f"{i:6d} {l[:170]}")
