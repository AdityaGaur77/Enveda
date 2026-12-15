import json
import re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"]]
pats = ["encode_spectra", "SpectrumCandidateModel", "best_validation_model", "sanpier", "config.json",
        "encode_molecules", "fp_score_weight", "temperature"]
for pat in pats:
    hits = [(i, ln) for i, c in enumerate(cells) for ln, l in enumerate(c.splitlines()) if pat in l]
    print(f"--- {pat}: {len(hits)}")
    for i, ln in hits[:6]:
        print(f"    cell {i:2d} line {ln}: {cells[i].splitlines()[ln].strip()[:150]}")
