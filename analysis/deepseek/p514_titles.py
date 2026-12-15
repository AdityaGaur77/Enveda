"""Print the first markdown cell (title block) of each p514 notebook + any md line naming a score."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NAMES = ["casmi26-0-514-exp355-ice-gl-guarded-h1n1",
         "casmi26-0-514-what-moved-the-board-78-arms",
         "casmi26-exp365-parent512-icegl065-r1lock",
         "casmi26-exp367-0514-top40-lam06",
         "casmi26-exp369-0514-nlcr1-gl065",
         "casmi-e120-verbatim-aditya-0514-icegl"]

SC = re.compile(r"0\.5\d\d|LB|score|Score|rank")
for n in NAMES:
    nb = json.loads((ROOT / "ref_notebooks/p514" / n / f"{n}.ipynb").read_text(encoding="utf-8"))
    mds = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "markdown"]
    print("=" * 100)
    print(n)
    print("-- first md cell --")
    print(mds[0][:1200] if mds else "(none)")
    hits = [ln.strip() for md in mds for ln in md.splitlines() if SC.search(ln) and "0.5" in ln]
    print("-- md lines naming a 0.5xx score (deduped, max 8) --")
    for h in list(dict.fromkeys(hits))[:8]:
        print("  " + h[:220])
