"""SCRATCH 2 (an_calib): dump the notebook cell that defines build_spectra / library_raw_edges."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    if "def build_spectra" in src or "def library_raw_edges" in src:
        print(f"===== cell {i} ({c['cell_type']}) =====")
        print(src[:6000])
        print("... [len", len(src), "]")
