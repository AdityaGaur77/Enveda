"""Dump the shipped analog cell source for reference."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "analysis/deepseek/casmi26-p514-kz.analog.ipynb").read_text(encoding="utf-8"))
src = "".join([c for c in nb["cells"] if c["cell_type"] == "code"][-1]["source"])
(ROOT / "analysis/deepseek/work/an_loss_shipped_cell.py").write_text(src, encoding="utf-8")
print(len(src))
