import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
lines = "\n".join("".join(c["source"]) for c in nb["cells"]).splitlines()

def show(a, b):
    print("=" * 30, a, b)
    print("\n".join(lines[a:b]))

show(8, 70)
show(1775, 1900)
