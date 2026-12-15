import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb, cells in d.items():
    hits = [(c["i"], c["h"]) for c in cells if "_an2" in c["src"] or "AN2_ON" in c["src"]]
    print(nb, hits)
