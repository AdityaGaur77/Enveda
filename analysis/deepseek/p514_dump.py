"""Dump every p514 notebook's code cells to analysis/deepseek/p514/work/<name>/cNN.py, and print the
knob-bearing assignment lines found anywhere in them."""
import json
import os
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "ref_notebooks/p514"
OUT = ROOT / "analysis/deepseek/p514/work"

NAMES = ["casmi26-0-514-exp355-ice-gl-guarded-h1n1",
         "casmi26-0-514-what-moved-the-board-78-arms",
         "casmi26-exp365-parent512-icegl065-r1lock",
         "casmi26-exp367-0514-top40-lam06",
         "casmi26-exp369-0514-nlcr1-gl065",
         "casmi-e120-verbatim-aditya-0514-icegl"]

KNOB = re.compile(r"^\s*([A-Z][A-Z0-9_]{2,})\s*=\s*(.{0,90})$")


def main():
    for n in NAMES:
        nb = json.loads((NB / n / f"{n}.ipynb").read_text(encoding="utf-8"))
        cells = [("".join(c.get("source", "")), i) for i, c in enumerate(nb["cells"]) if c.get("cell_type") == "code"]
        d = OUT / n
        d.mkdir(parents=True, exist_ok=True)
        print("=" * 110)
        print(n, "| code cells", len(cells))
        for k, (src, i) in enumerate(cells):
            (d / f"c{k:02d}.py").write_text(src, encoding="utf-8")
        seen = {}
        for src, i in cells:
            for ln in src.splitlines():
                m = KNOB.match(ln)
                if not m:
                    continue
                key, val = m.group(1), m.group(2).strip()
                if key in ("FIELD", "BUNDLE", "OUT", "ROOT", "PATH", "HERE"):
                    continue
                seen.setdefault(key, []).append(val)
        for key in sorted(seen):
            vals = sorted(set(seen[key]))
            if len(vals) > 4:
                vals = vals[:4] + ["..."]
            print(f"  {key:26s} {' | '.join(vals)[:150]}")


if __name__ == "__main__":
    main()
