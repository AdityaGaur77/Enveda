import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"]]
src = cells[7]
out = Path(r"analysis/deepseek/work/nb_cell7.py")
out.write_text(src, encoding="utf-8")
print("cell7 chars", len(src), "lines", src.count("\n"))
