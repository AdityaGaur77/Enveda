import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"])
    first = [l for l in s.splitlines() if l.strip()][:1]
    print(f"{i:2d} {c['cell_type'][:4]} {len(s):7d}  {first[0][:136] if first else ''}")
