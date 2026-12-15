import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb, idxs in (("p521", [10, 12, 25]), ("omer", [11, 13, 26])):
    for c in d[nb]:
        if c["i"] in idxs:
            print(f"\n===== {nb}[{c['i']}] =====")
            print(c["src"])
