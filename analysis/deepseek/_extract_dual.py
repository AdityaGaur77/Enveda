import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if "_dual_mode_mass_sync" in src:
        out = ROOT / "analysis/deepseek/work/dualsync_cell_a511.py"
        out.write_text(src, encoding="utf-8", newline="\n")
        print(f"cell {i} ({len(src)} B) -> {out}")
        print("\n".join(src.splitlines()[:6]))
        break
else:
    print("not found")
