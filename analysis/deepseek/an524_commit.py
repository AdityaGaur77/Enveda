import json, sys, re
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
for nb in ("omer",):
    for c in d[nb]:
        for i, ln in enumerate(c["src"].splitlines()):
            if re.search(r"COMMIT_MODE|IS_RERUN|SMOKE_N|COMMIT_N", ln) and "COMMIT_MODE = " not in ln:
                print(f"{nb}[{c['i']}] L{i+1}: {ln[:200]}")
