import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))
code = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
whole = "\n@@CELL@@\n".join(code)
needle = sys.argv[1] if len(sys.argv) > 1 else "DUAL_MODE_MAX_PPM"
print(f"occurrences of {needle!r} in code text: {whole.count(needle)}")
for i, s in enumerate(code):
    if needle in s:
        lines = s.splitlines()
        for j, ln in enumerate(lines):
            if needle in ln:
                print(f"\n-- cell {i} line {j+1}: {ln.strip()[:160]}")
                a, b = max(0, j - 12), min(len(lines), j + 13)
                print("\n".join(f"  {k+1:3d}: {lines[k]}" for k in range(a, b)))
