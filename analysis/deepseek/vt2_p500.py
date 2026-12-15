import json
from pathlib import Path
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
p = ROOT / "kaggle/p500/casmi26-p500.ipynb"
nb = json.loads(p.read_text(encoding="utf-8"))
print("cells", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    s = "".join(c.get("source", []))
    marks = [t for t in ("_VT_FILES", "VT_RULE", "vt_core", "VIRTUAL NATURAL-PRODUCT", "kmax", "vt_lists") if t in s]
    if marks:
        print(i, c["cell_type"], len(s), marks)
