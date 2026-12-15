import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
src = {c["h"]: c["src"] for c in d["p521"]}
cfg = src["3a999ad2fcef"]
for i, ln in enumerate(cfg.splitlines()):
    if any(k in ln for k in ("ROOT", "NB_T0", "COMMIT", "IS_RERUN", "WORK", "working")):
        print(f"{i+1:4d}: {ln}")
print("\n---- first 30 lines")
print("\n".join(cfg.splitlines()[:30]))
