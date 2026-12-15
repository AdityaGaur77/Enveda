"""Dump kaggle/p514-kz code cells to analysis/deepseek/work/series/ and locate the N-1c block."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
OUT = ROOT / "analysis/deepseek/work/series"
OUT.mkdir(parents=True, exist_ok=True)

nb = json.loads(NB.read_text(encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
print("cells total", len(nb["cells"]), "code", len(code))
for i, c in enumerate(code):
    src = "".join(c["source"])
    (OUT / f"c{i:02d}.py").write_text(src, encoding="utf-8")

# find cells mentioning molecular networking / neighbour
import re
pat = re.compile(r"(NLC|N-1c|N1C|neighbo|networ|NLC_|NLC\.)", re.I)
for i, c in enumerate(code):
    src = "".join(c["source"])
    if pat.search(src):
        hits = [m.start() for m in pat.finditer(src)]
        print(f"--- cell {i}: {len(hits)} hits")
        for h in hits[:12]:
            ln = src[:h].count("\n")
            print(f"   L{ln}: {src.splitlines()[ln][:180]}")
