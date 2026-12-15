"""Find every line mentioning k14 / dedup in p524 code cells, with its cell index."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "kaggle/p524/casmi26-p524.ipynb").read_text(encoding="utf-8"))
pat = re.compile(r"(k14|dedup|identical_key|seen_key)", re.I)
for i, c in enumerate(nb["cells"]):
    if c.get("cell_type") != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    lines = src.splitlines()
    hitlines = [(j, ln) for j, ln in enumerate(lines) if pat.search(ln)]
    if hitlines:
        print(f"\n===== cell {i}: {len(hitlines)} hit lines of {len(lines)}")
        for j, ln in hitlines:
            lo, hi = max(0, j - 3), min(len(lines), j + 6)
            print(f"-- lines {lo+1}-{hi}")
            print("\n".join(lines[lo:hi]))
