import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb in ("omer", "kozy", "roma"):
    print(f"\n===== {nb} tail =====")
    for c in d[nb][-10:]:
        print(f"  [{c['i']:2d}] {c['h']} n={c['n']:3d} | {c['src'].splitlines()[0][:80]}")
print(f"\n===== omer head =====")
for c in d["omer"][:6]:
    print(f"  [{c['i']:2d}] {c['h']} n={c['n']:3d} | {c['src'].splitlines()[0][:80]}")
