import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
lines = "\n".join("".join(c["source"]) for c in nb["cells"]).splitlines()
print("\n".join(lines[1222:1300]))
print("=" * 30)
print("\n".join(lines[1640:1675]))
print("=" * 30)
print("\n".join(lines[1490:1600]))
