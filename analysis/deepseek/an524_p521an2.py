import json, sys, re
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb in ("p521",):
    for c in d[nb]:
        for kw in ("AN2", "analog", "rank 2", "rank-2", "insert"):
            if kw in c["src"]:
                ls = [l.strip() for l in c["src"].splitlines() if kw.lower() in l.lower()]
                print(f"{nb}[{c['i']}] {c['h']} kw={kw!r} hits={len(ls)}")
                for l in ls[:4]:
                    print("    ", l[:150])
                break
