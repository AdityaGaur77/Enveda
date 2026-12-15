import json
from pathlib import Path

nb = json.loads(Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb").read_text(encoding="utf-8"))
src = "".join(nb["cells"][30]["source"])
lines = src.splitlines()
for i in range(210, min(245, len(lines))):
    print(f"{i+1}: {repr(lines[i])}")
