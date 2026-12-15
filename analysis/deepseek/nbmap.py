import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
print("bytes", p.stat().st_size, "cells", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"])
    head = s.strip().splitlines()[0][:100] if s.strip() else ""
    print(f"{i:3d} {c['cell_type']:8s} {len(s):6d}  {head}")
