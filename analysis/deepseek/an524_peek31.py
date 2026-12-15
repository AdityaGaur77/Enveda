import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb in ("p521",):
    for c in d[nb]:
        if c["i"] in (31, 32):
            print(f"===== {nb}[{c['i']}] =====")
            print(c["src"][:6000])
