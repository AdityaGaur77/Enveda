import json, sys
from pathlib import Path
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
names = list(d)
for nb in names:
    print(f"{nb:6s} codecells={len(d[nb]):3d} lines={sum(c['n'] for c in d[nb]):5d} hashes={len({c['h'] for c in d[nb]})}")
print()
base = {c["h"] for c in d["omer"]}
for nb in names:
    hs = {c["h"] for c in d[nb]}
    print(f"{nb:6s} shared_with_omer={len(hs & base):3d} only_here={sorted(hs - base)}")
print()
# per-notebook ordered hash diffs vs omer (by hash set, with line counts)
om = {c["h"]: c for c in d["omer"]}
for nb in names:
    uniq = [c for c in d[nb] if c["h"] not in om]
    print(f"\n{nb}: {len(uniq)} cells not in omer")
    for c in uniq:
        print(f"   [{c['i']}] {c['h']} lines={c['n']}  first={c['src'].splitlines()[0][:90]}")
