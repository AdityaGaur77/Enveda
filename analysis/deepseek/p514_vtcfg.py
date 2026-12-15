"""Full VT_CFG / NPX / NLC knob values per notebook, plus the fusion rerank call, untruncated."""
import re
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\p514\work")
NAMES = ["OURS",
         "casmi26-0-514-exp355-ice-gl-guarded-h1n1",
         "casmi26-0-514-what-moved-the-board-78-arms",
         "casmi26-exp365-parent512-icegl065-r1lock",
         "casmi26-exp367-0514-top40-lam06",
         "casmi26-exp369-0514-nlcr1-gl065",
         "casmi-e120-verbatim-aditya-0514-icegl"]

WANT = [("VT_CFG", r"^\s*VT_CFG\s*=\s*\{"),
        ("VT_RULE", r"^\s*VT_RULE\s*=\s*\{"),
        ("NPX_LAM", r"NPX_LAM"),
        ("NLC_W", r"^\s*NLC_W\s*="),
        ("NLC_ON", r"^\s*NLC_ON\s*=")]


def find(name, pat):
    d = W / name
    out = []
    for f in sorted(d.glob("c*.py")):
        for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines()):
            if re.search(pat, ln):
                out.append(f"{f.stem}:{i+1} {ln.strip()}")
    return out


for label, pat in WANT:
    print("=" * 110)
    print(label)
    for n in NAMES:
        for h in find(n, pat)[:6]:
            print(f"  {n[:40]:42s} {h[:400]}")
