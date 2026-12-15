import json
from pathlib import Path

p = Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
open(r"analysis/deepseek/work/an_nnetcell.py", "w", encoding="utf-8").write(cell)
for key in ("def _nnet_timecheck", "def build_spectra", "def _nnet_memcheck"):
    i = cell.find(key)
    print("=" * 30, key, i)
    print(cell[i:i + 900])
