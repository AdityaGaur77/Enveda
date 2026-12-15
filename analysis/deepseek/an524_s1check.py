import json, difflib, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
d = json.loads((ROOT/"analysis/deepseek/_an524_cells.json").read_text(encoding="utf-8"))
a = {c["h"]: c["src"] for c in d["roma"]}["f15f87b3a0aa"]
b = {c["h"]: c["src"] for c in d["kozy"]}["5941be0e8032"]
diff = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "roma.AN2", "kozy.AN2", lineterm="", n=2))
print("\n".join(diff) if diff else "IDENTICAL")
print("\nlines:", len(a.splitlines()), len(b.splitlines()))
print("only-line diff:", [l for l in diff if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))])
