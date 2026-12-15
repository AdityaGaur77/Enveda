"""Write the full text of one markdown cell of one p514 notebook."""
import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
name, idx, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
nb = json.loads((ROOT / "ref_notebooks/p514" / name / f"{name}.ipynb").read_text(encoding="utf-8"))
src = "".join(nb["cells"][idx].get("source", ""))
Path(out).write_text(src, encoding="utf-8")
print(len(src), "chars ->", out)
