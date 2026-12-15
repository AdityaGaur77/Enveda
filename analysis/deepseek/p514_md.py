"""Dump markdown cells of the 78-arms notebook (titles + tables) and of kz, so we can read claimed scores."""
import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "ref_notebooks/p514"
name = sys.argv[1]
nb = json.loads((NB / name / f"{name}.ipynb").read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c.get("cell_type") != "markdown":
        continue
    src = "".join(c.get("source", ""))
    print(f"===== md cell {i} ({len(src)} chars) =====")
    print(src[:6000])
