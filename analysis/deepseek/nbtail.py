import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
print("cells", len(nb["cells"]), "bytes", len(src))
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"])
    print(i, c["cell_type"], len(s), repr(s[:90]))
print("=" * 40)
tail = src.splitlines()
print("\n".join(tail[-60:]))
