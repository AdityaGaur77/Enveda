import json
import re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
lines = src.splitlines()
print("lines", len(lines))
pats = ["tier", "pubchem", "PCPOOL", "searchsorted", "SLOTS_GENTLE", "merge"]
for pat in pats:
    idx = [i for i, l in enumerate(lines) if re.search(pat, l, re.I)]
    print(f"\n=== {pat}: {len(idx)} lines")
    for i in idx[:12]:
        print(f"{i:6d} {lines[i][:150]}")
