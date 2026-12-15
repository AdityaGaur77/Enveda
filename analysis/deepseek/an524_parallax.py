import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb, cells in d.items():
    for c in cells:
        if "parallax_physical" in c["src"] or "spectral_parallax" in c["src"]:
            print(nb, c["i"], c["n"], [ln[:100] for ln in c["src"].splitlines() if "parallax" in ln.lower()][:6])
