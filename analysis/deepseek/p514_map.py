"""Map every code cell of kz (exp355) onto our a511-nist notebook and vice versa, by normalised similarity."""
import difflib
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OURS = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"
KZ = ROOT / "ref_notebooks/p514/casmi26-0-514-exp355-ice-gl-guarded-h1n1/casmi26-0-514-exp355-ice-gl-guarded-h1n1.ipynb"
EXP365 = ROOT / "ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock/casmi26-exp365-parent512-icegl065-r1lock.ipynb"


def cells(p):
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    return ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]


def norm(s):
    out = []
    for ln in s.splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            out.append(re.sub(r"\s+", " ", ln))
    return out


def head(s):
    return next((ln.strip() for ln in s.splitlines() if ln.strip()), "")[:62]


def match(A, B, la, lb):
    NB = [norm(b) for b in B]
    print(f"# {la} ({len(A)} code cells) -> {lb} ({len(B)} code cells)")
    for i, a in enumerate(A):
        an = norm(a)
        best, bi = 0.0, -1
        for j, b in enumerate(NB):
            r = difflib.SequenceMatcher(None, an, b).ratio()
            if r > best:
                best, bi = r, j
        print(f"  {la} c{i:02d} {len(a):7d} -> {lb} c{bi:02d} {len(B[bi]):7d} sim={best:.2f}  {head(a)}")
    print()


def main():
    o, k, x = cells(OURS), cells(KZ), cells(EXP365)
    globals()["cells"] = cells
    match(k, o, "kz", "ours")
    match(o, k, "ours", "kz")
    match(o, x, "ours", "exp365")


if __name__ == "__main__":
    main()
