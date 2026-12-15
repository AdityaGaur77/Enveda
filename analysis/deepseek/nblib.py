import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
lines = src.splitlines()
print("\n".join(lines[1370:1420]))
print("=" * 100)
print("\n".join(lines[1490:1600]))
