import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
lines = "\n".join("".join(c["source"]) for c in nb["cells"]).splitlines()
print("\n".join(lines[4375:4425]))
print("=" * 30)
print("\n".join(lines[1690:1725]))
