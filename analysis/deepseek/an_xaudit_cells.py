"""AN-XAUDIT: print frozen-pipeline cells 26/35/36/37 (engine-1 config + code)."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "analysis/deepseek/work/an_xaudit_frozen_0465.ipynb").read_text(encoding="utf-8"))
out = []
for i in (26, 35, 36, 37, 39):
    src = "".join(nb["cells"][i].get("source", ""))
    out.append("=" * 100)
    out.append(f"CELL {i}")
    out.append(src[:9000])
(ROOT / "analysis/deepseek/work/an_xaudit_cells.txt").write_text("\n".join(out), encoding="utf-8")
print("wrote analysis/deepseek/work/an_xaudit_cells.txt")
