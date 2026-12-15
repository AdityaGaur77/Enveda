import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
print("cells", len(cells))
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    for m in re.finditer(r"def\s+metric_identity\s*\(", src):
        a = max(0, m.start() - 200)
        b = min(len(src), m.start() + 1500)
        print("=" * 70)
        print("cell", i, "at", m.start())
        print(src[a:b])
