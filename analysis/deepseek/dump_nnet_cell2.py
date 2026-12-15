import json
from pathlib import Path

NB = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
Path(r"analysis/deepseek/work/nnet_cell.py").write_text(cell, encoding="utf-8")
print("chars", len(cell), "lines", cell.count("\n"))
