import json
from pathlib import Path

nb = json.loads(Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb").read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    if "NB_T0" in src:
        lines = [l for l in src.splitlines() if "NB_T0" in l]
        print(i, c["cell_type"], lines[:3])
