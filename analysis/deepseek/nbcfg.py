import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
lines = src.splitlines()
print("\n".join(lines[4201:4206]))
print("=" * 100)
for i in range(4244, 4345):
    print(f"{i:6d} {lines[i]}")
