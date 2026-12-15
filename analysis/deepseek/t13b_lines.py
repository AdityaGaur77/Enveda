import json
from pathlib import Path

R = Path(r"C:/Users/adity/Downloads/Enveda")
p = next((R / "kaggle/p531wcap").glob("*.ipynb"))
nb = json.loads(p.read_text(encoding="utf8"))
src = "".join(nb["cells"][41]["source"]).split("\n")
for i, line in enumerate(src, 1):
    if any(k in line for k in ("agreed", "cands.append", "min(z", "sort(key", "sel = fires", "C2_CAP")):
        print(f"{i:4d}: {line}")
