"""The two knobs that differ outside the fusion cell: VT_CFG['NEURAL'] entries and NLC switches."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OURS = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"
KZ = ROOT / "ref_notebooks/p514/casmi26-0-514-exp355-ice-gl-guarded-h1n1/casmi26-0-514-exp355-ice-gl-guarded-h1n1.ipynb"


def cells(p):
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    return ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]


def show(tag, tests):
    for c in cells(tests[0]):
        t = c
        if any(k in t for k in tests[1]):
            for pat in tests[2]:
                for m in re.finditer(pat, t):
                    line = t[m.start():t.find("\n", m.start())]
                    print(f"{tag}: {line.strip()[:300]}")
            break


for tag, p in (("ours", OURS), ("kz  ", KZ)):
    print("=" * 90, tag)
    cs = cells(p)
    for i, c in enumerate(cs):
        if "'NEURAL'" in c or "NEURAL':" in c or "NLC_ON" in c or "OLEAN" in c:
            lines = [ln.strip() for ln in c.splitlines()
                     if re.search(r"NEURAL|NLC_|NLC =|ENABLE_NLC", ln) and not ln.strip().startswith("#")]
            if lines:
                print(f"  code cell {i}:")
                for ln in lines:
                    print("    |", ln[:400])
