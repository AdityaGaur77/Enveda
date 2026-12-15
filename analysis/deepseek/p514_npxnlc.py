"""Per-notebook: NPX_LAM assignments, NLC switches, and the NLC stage presence."""
import json
import re
from pathlib import Path

NB = Path(r"C:\Users\adity\Downloads\Enveda\ref_notebooks\p514")
OURS = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\a511-nist\casmi26-a511-nist.ipynb")

TARGETS = [(d.name, d / f"{d.name}.ipynb") for d in sorted(p for p in NB.iterdir() if p.is_dir())]
TARGETS.append(("a511-nist", OURS))

PAT = re.compile(r"^\s*(?:_?NPX_LAM|NLC_ON|NLC_W|NLC_RANK1|HAL)\s*=|^\s*NPX_LAM\s*=", re.M)

for name, p in TARGETS:
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    code = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]
    print("=" * 100)
    print(name)
    for i, c in enumerate(code):
        hits = []
        for line in c.splitlines():
            s = line.strip()
            if s.startswith("#"):
                continue
            if re.match(r"^(_?NPX_LAM|NLC_ON|NLC_W|NLC_RANK1)\s*=", s):
                hits.append(s[:120])
            if "0.38" in s and "NPX" in s:
                hits.append("0.38-IN-LINE " + s[:120])
        if hits:
            print(f"  c{i:02d}: " + " | ".join(dict.fromkeys(hits)))
    nlc_cells = [i for i, c in enumerate(code) if "NLC_ON" in c]
    print(f"  NLC stage cells: {nlc_cells}")
