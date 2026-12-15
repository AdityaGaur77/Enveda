import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
needles = ["Dual-Mode", "Dual Mode", "dualsync", "mass_sync", "DUAL", "Stage 6c", "pre_apex_extlib",
           "FROZEN", "frozen"]
code = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
allc = ["".join(c.get("source", [])) for c in nb["cells"]]
for n in needles:
    hits = [i for i, s in enumerate(allc) if n in s]
    print(f"{n!r}: cells {hits}")
print("\ncell map (all cells):")
for i, s in enumerate(allc):
    kind = "code" if nb["cells"][i].get("cell_type") == "code" else "md"
    head = " | ".join(s.splitlines()[:1])[:110]
    print(f"[{i:2d}] {kind:4s} {len(s):>7d}  {head}")
