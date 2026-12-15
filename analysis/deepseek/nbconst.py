import json, re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
lines = src.splitlines()
for pat in [r"_NNET_LIB_K\s*=", r"_NNET_LIB_M\s*=", r"_NNET_LIB_ROWS\s*=", r"_NNET_ADDUCTS\s*=",
            r"_NNET_TAU", r"lib_edges\.json", r"structures\.json", r"_NNET_LIB_BATCH\s*="]:
    print("=" * 20, pat)
    for i, l in enumerate(lines):
        if re.search(pat, l):
            print(f"{i:6d} {l[:200]}")
