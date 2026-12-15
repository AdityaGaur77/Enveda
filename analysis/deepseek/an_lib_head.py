import json
from pathlib import Path

NB = Path(r"C:/Users/adity/Downloads/Enveda/kaggle/p514-kz/casmi26-p514-kz.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
head = cell.split("\ndef run(")[0]
lines = head.splitlines()
print(len(lines), "lines")
for i, l in enumerate(lines):
    print(f"{i:4d} {l}")
