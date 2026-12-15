"""Knob-only diff: ours vs kz (NPX, VT) and ours vs exp365 (VT), plus the fusion-cell knob table for all six."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "ref_notebooks/p514"
OURS = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"
KZ = NB / "casmi26-0-514-exp355-ice-gl-guarded-h1n1/casmi26-0-514-exp355-ice-gl-guarded-h1n1.ipynb"
X365 = NB / "casmi26-exp365-parent512-icegl065-r1lock/casmi26-exp365-parent512-icegl065-r1lock.ipynb"

KNOB = re.compile(r"^\s*_?[A-Z][A-Z0-9_]{2,}\s*=\s*[^=]")
DECIDE = re.compile(r"rerank_multi\(|\]\[|_top25|_base_scores|min_covered|top_n=|_fms|ice_candidates|budget_s=|ICEGL_GL_POLICY\s*=|_dev\s*=")


def cells(p):
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    return ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]


def knobs(src):
    out = []
    for ln in src.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if KNOB.match(ln) or DECIDE.search(s):
            out.append(re.sub(r"\s+", " ", s))
    return out


def side(a, b, la, lb, cap=40):
    A, B = knobs(a), knobs(b)
    sb = set(B)
    print(f"--- in {la}, not in {lb} ({la} {len(A)} knob lines, {lb} {len(B)}) ---")
    for x in A:
        if x not in sb:
            print("  - " + x[:180])
    sa = set(A)
    print(f"--- in {lb}, not in {la} ---")
    for x in B:
        if x not in sa:
            print("  + " + x[:180])


def main():
    o, k, x = cells(OURS), cells(KZ), cells(X365)
    print("=" * 100)
    print("NPX cell: ours c21 vs kz c21")
    side(o[21], k[21], "ours", "kz")
    print("=" * 100)
    print("VT cell: ours c30 vs kz c24")
    side(o[30], k[24], "ours", "kz")
    print("=" * 100)
    print("VT cell: ours c30 vs exp365 c31")
    side(o[30], x[31], "ours", "exp365")


if __name__ == "__main__":
    main()
