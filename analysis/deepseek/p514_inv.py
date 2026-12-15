"""Structural inventory of the six p514 reference notebooks + our a511 base."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "ref_notebooks/p514"
OURS = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"

NAMES = ["casmi26-0-514-exp355-ice-gl-guarded-h1n1",
         "casmi26-0-514-what-moved-the-board-78-arms",
         "casmi26-exp365-parent512-icegl065-r1lock",
         "casmi26-exp367-0514-top40-lam06",
         "casmi26-exp369-0514-nlcr1-gl065",
         "casmi-e120-verbatim-aditya-0514-icegl"]


def load(p):
    nb = json.loads(Path(p).read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "code"]
    return nb, cells


def firstline(s, n=70):
    for ln in s.splitlines():
        t = ln.strip()
        if t and not t.startswith("#!"):
            return t[:n]
    return ""


def main():
    print("=" * 100)
    nb, cells = load(OURS)
    print(f"OURS a511-nist: cells={len(nb['cells'])} code={len(cells)} chars={sum(map(len, cells))}")
    for i, c in enumerate(cells):
        print(f"  {i:3d} {len(c):7d}  {firstline(c)}")

    for n in NAMES:
        p = NB / n / f"{n}.ipynb"
        nb, cells = load(p)
        print("=" * 100)
        print(f"{n}: cells={len(nb['cells'])} code={len(cells)} chars={sum(map(len, cells))}")
        for i, c in enumerate(cells):
            print(f"  {i:3d} {len(c):7d}  {firstline(c)}")


if __name__ == "__main__":
    main()
