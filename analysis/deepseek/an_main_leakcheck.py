"""Leak audit of the anmain prep: no query may see its own truth key in its library neighbour list."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/anmain"
bad = 0
total = 0
for k in (0, 1, 2):
    prep = json.loads((OUT / f"sim{k}_prep.json").read_text(encoding="utf-8"))
    truth = prep["truth"]
    for mid, edges in prep["lib_edges"].items():
        total += 1
        if truth.get(mid) and any(ik == truth[mid] for ik, *_ in edges):
            bad += 1
            print("SELF EDGE", k, mid, truth[mid])
    # any truth key at all in this shard's library edges (cross-molecule leak)?
    allkeys = set(truth.values())
    cross = sum(1 for edges in prep["lib_edges"].values() for ik, *_ in edges if ik in allkeys)
    print(f"shard {k}: queries {len(prep['lib_edges'])}  cross-truth edges {cross}")
print(f"checked {total} queries, self edges {bad}")
