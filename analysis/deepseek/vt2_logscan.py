import glob
import os
import re

ROOT = r"C:\Users\adity\Downloads\Enveda"
pats = ["*vt509*.log", "*vt*.log"]
seen = []
for pat in pats:
    for p in glob.glob(os.path.join(ROOT, "analysis", "*", "work", pat)):
        if p not in seen:
            seen.append(p)
for p in seen:
    t = open(p, encoding="utf-8", errors="replace").read()
    lines = [ln for ln in t.splitlines() if re.search(r"\[vt|vt2|n_window|window", ln)]
    if not lines:
        continue
    print("==", os.path.relpath(p, ROOT), len(t))
    for ln in lines[:40]:
        print("   ", ln[:300])
