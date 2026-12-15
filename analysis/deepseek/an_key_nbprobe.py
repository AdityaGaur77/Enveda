"""Locate dedup / metric-key code inside the shipped notebooks (p524, p521, and an analog cell)."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
PAT = re.compile(r"(dedup|InChIKey|ik14|ic14|FINAL_CLEAN|METRIC_TAIL|score_key|inchikey|key =|_key\()", re.I)

for rel in ("kaggle/p524/casmi26-p524.ipynb", "kaggle/p521/casmi26-p521.ipynb"):
    p = ROOT / rel
    if not p.exists():
        print("MISSING", rel)
        continue
    nb = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 30, rel, "cells", len(nb["cells"]))
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        hits = sorted({m.group(0) for m in PAT.finditer(src)})
        if any(h.lower() in ("dedup", "inchikey", "ik14", "ic14", "final_clean", "metric_tail", "score_key") for h in hits):
            print(f"\n--- cell {i} hits={hits}\n{src[:2500]}")
