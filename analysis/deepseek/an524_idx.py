import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
d = json.loads((OUT / "_an524_cells.json").read_text(encoding="utf-8"))
sigs = {}
for nb, cells in d.items():
    # signature by first line
    print("##", nb, len(cells))
    print("  ", [(c["i"], c["h"], c["n"]) for c in cells])
