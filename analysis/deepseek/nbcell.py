import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
for i in (18, 20, 21, 29):
    s = "".join(nb["cells"][i]["source"])
    print("=" * 100)
    print("CELL", i, "len", len(s))
    print(s[:3000])
