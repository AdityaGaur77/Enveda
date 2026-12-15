"""Show the parent-spectrum (PS) block in exp365's VT cell and the author's note."""
import json, re
from pathlib import Path

NB = Path(r"ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock"
          r"/casmi26-exp365-parent512-icegl065-r1lock.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
cells = nb["cells"]
src53 = "".join(cells[53]["source"])
print("===== markdown cell 52 =====")
print("".join(cells[52]["source"]))
print("\n===== cell 53 PS mentions =====")
for ln in src53.splitlines():
    if re.search(r"\bPS\b|_ps\b|\bps\b|parent", ln):
        print(ln)
print("\n===== cell 53 head (60 lines) =====")
print("\n".join(src53.splitlines()[:60]))
