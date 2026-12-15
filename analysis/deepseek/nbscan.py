import json
import re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
lines = src.splitlines()

pats = [r"PUB", r"pubchem", r"tier", r"EXTRA", r"rglob", r"glob\(", r"INPUT", r"candidate",
        r"library_stage", r"def build_spectra", r"def load_library", r"structures"]
for pat in pats:
    hits = [(i, l) for i, l in enumerate(lines) if re.search(pat, l, re.I)]
    print("=" * 25, pat, len(hits))
    for i, l in hits[:25]:
        print(f"{i:6d} {l.strip()[:180]}")
