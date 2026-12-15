import json
from pathlib import Path

a = Path(r"kaggle/p514-analog/casmi26-p514-analog.ipynb")
b = Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb")


def cells(p):
    return ["".join(c["source"]) for c in json.loads(p.read_text(encoding="utf-8"))["cells"]]


ca, cb = cells(a), cells(b)
print("cells", len(ca), len(cb), "bytes", a.stat().st_size, b.stat().st_size)
na = next(c for c in ca if "def build_spectra" in c)
nb = next(c for c in cb if "def build_spectra" in c)
print("nnet identical", na == nb, len(na), len(nb))
print("last cells identical", ca[-1] == cb[-1])
print("first 60 of analog last cell:", ca[-1][:120].replace("\n", " | "))
