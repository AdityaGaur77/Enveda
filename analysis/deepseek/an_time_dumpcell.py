import json
from pathlib import Path
p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
cell = "".join(nb["cells"][30]["source"])
Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_analog_cell.py").write_text(cell, encoding="utf-8")
print(len(cell))
print(cell)
