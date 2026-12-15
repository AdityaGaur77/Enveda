"""SCRATCH 3 (an_calib): dump the rest of notebook cell 17 (library_raw_edges and scoring)."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
i = cell.find("def modified_cosine")
j = cell.find("def run(")
print(cell[i:j])
