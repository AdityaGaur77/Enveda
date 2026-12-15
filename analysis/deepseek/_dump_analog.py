import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
src = "".join(nb["cells"][30]["source"])
lines = src.splitlines()
# dump lines 225-260 (the molecule loop area)
for i in range(224, min(260, len(lines))):
    print(f"{i+1}: {lines[i]}")
