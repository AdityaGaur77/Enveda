"""AN-XAUDIT: show the v69-fair0 CFG cell (which knobs made it the clean sim)."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "kaggle/v69-fair0/casmi26-v69-fair0.ipynb").read_text(encoding="utf-8"))
hits = []
for i, c in enumerate(nb["cells"]):
    if c.get("cell_type") != "code":
        continue
    src = "".join(c.get("source", ""))
    if any(k in src for k in ("NEWRK_FILE", "SIM_SRC", "ENG1_BANK", "ENG2_FAIR", "SIM=1")):
        lines = [ln.rstrip() for ln in src.splitlines()
                 if any(k in ln for k in ("NEWRK", "SIM_SRC", "ENG1_BANK", "ENG2_FAIR",
                                          "SIM=", "DUMP_ROWS", "SIM_DETRAIN", "SIM_SHARD", "SIM_NSHARD"))]
        hits.append((i, lines))
for i, lines in hits:
    print("cell", i)
    for ln in lines:
        print("   ", ln[:200])
