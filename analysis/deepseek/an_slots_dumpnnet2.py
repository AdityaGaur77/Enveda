import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb").read_text(encoding="utf-8"))
src = "".join(nb["cells"][17]["source"])
(ROOT / "analysis/deepseek/work/an_slots_nnet17.py").write_text(src, encoding="utf-8")
print(len(src))
import re
for name in ("def load_library", "def library_raw_edges", "def select_library_edges", "def _lib"):
    i = src.find(name)
    print(name, i)
