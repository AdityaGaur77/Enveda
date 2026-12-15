import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
pat = re.compile(r"submission_[A-Za-z0-9_]+\.csv|_pre_[a-z0-9_]+")
for nb, cells in d.items():
    hits = {}
    for c in cells:
        for m in pat.findall(c["src"]):
            hits.setdefault(m, []).append(c["i"])
    print(nb, {k: v for k, v in hits.items()})
