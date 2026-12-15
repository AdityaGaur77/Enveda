import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "ref_notebooks/p514"
TARGETS = sorted(p for p in NB.iterdir() if p.is_dir())
TARGETS.append(ROOT / "kaggle/a511-nist")

for d in TARGETS:
    p = d / f"{d.name}.ipynb" if d.name != "a511-nist" else d / "casmi26-a511-nist.ipynb"
    nb = json.loads(p.read_text(encoding="utf-8"))
    code = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]
    hits = []
    for i, c in enumerate(code):
        if "FROZEN_B64" in c or "_VT_FILES" in c or len(c) > 60000:
            continue
        n = c.count("NLC")
        if n:
            hits.append((i, n, c.strip().splitlines()[0][:70]))
    print(f"{d.name:52s} {hits}")
