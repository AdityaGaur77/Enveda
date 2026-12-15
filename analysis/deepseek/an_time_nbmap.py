import json, sys
from pathlib import Path
p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
print("cells", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    head = src.splitlines()[0] if src else ""
    print(i, c["cell_type"], len(src), repr(head[:90]))
    for mk in ("# ===== ANALOG", "def build_spectra", "def _analog_overlay", "def _analog_init", "NB_T0", "_AN_BUDGET"):
        if mk in src:
            print("    marker", mk)
