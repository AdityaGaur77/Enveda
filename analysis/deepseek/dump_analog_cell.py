import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"]]
last = cells[-1]
Path(r"analysis/deepseek/work/analog_cell_shipped.py").write_text(last, encoding="utf-8")
print("cells", len(cells), "last cell chars", len(last), "lines", last.count("\n"))
print("---- first 120 lines ----")
print("\n".join(last.splitlines()[:120]))
