import json
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else r"kaggle/p514-analog/casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
print("cells", len(nb["cells"]), "bytes", p.stat().st_size)
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    print(f"{i:3d} {c['cell_type']:8s} {len(src):6d}  {src.splitlines()[0][:110] if src.strip() else ''}")
