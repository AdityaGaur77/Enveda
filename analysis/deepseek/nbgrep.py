import json
import re
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-kz\casmi26-p514-kz.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
src = "\n".join("".join(c["source"]) for c in nb["cells"])
print("total chars", len(src))
for pat in ["pc_mass", "pc_off", "pc_smiles", "pc_ik14", "pc_lsid", "PPM", "pubchem-tier",
            "SLOTS", "def run_", "def stage", "encode_molecules"]:
    hits = [(m.start(), src[max(0, m.start() - 60):m.start() + 90].replace("\n", " ")) for m in re.finditer(re.escape(pat), src)]
    print(f"\n=== {pat}: {len(hits)}")
    for off, ctx in hits[:6]:
        print(f"  @{off} {ctx}")
