import json, sys, re
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb in ("p521", "omer"):
    for c in d[nb]:
        for i, ln in enumerate(c["src"].splitlines()):
            if re.search(r"\bROOT\s*=|\bROOT\b", ln) and "ROOT" in ln:
                print(f"{nb}[{c['i']}] L{i+1}: {ln[:160]}")
