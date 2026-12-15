"""Pull every markdown line that could be a leaderboard claim from the 6 p514 notebooks."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "ref_notebooks/p514"
NAMES = ["casmi26-0-514-exp355-ice-gl-guarded-h1n1",
         "casmi26-0-514-what-moved-the-board-78-arms",
         "casmi26-exp365-parent512-icegl065-r1lock",
         "casmi26-exp367-0514-top40-lam06",
         "casmi26-exp369-0514-nlcr1-gl065",
         "casmi-e120-verbatim-aditya-0514-icegl"]

PAT = re.compile(r"(0\.5\d\d\b|\bLB\b|leaderboard|page score|scored)")
for n in NAMES:
    nb = json.loads((NB / n / f"{n}.ipynb").read_text(encoding="utf-8"))
    mds = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "markdown"]
    hits = []
    for md in mds:
        for ln in md.splitlines():
            s = ln.strip()
            if PAT.search(s) and len(s) > 20:
                hits.append(s)
    print("=" * 100)
    print(n, f"({len(hits)} hits)")
    for s in list(dict.fromkeys(hits))[:14]:
        print("  |", s[:250])
