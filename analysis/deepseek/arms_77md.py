import json, re, sys
from pathlib import Path

NB = Path(r"ref_notebooks/new511_alexchilton_casmi26-0-511-what-moved-the-board-77-arms/casmi26-0-511-what-moved-the-board-77-arms.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
md = ["".join(c.get("source", "")) for c in nb["cells"] if c.get("cell_type") == "markdown"]
print("md cells", len(md), "chars", sum(map(len, md)))
for i, s in enumerate(md):
    if re.search(r"\bC(7|8|9|10|11|12|13)\b|nobody ran|not a result|not results", s):
        print(f"\n--- md {i} ({len(s)} chars) ---")
        for ln in s.splitlines():
            if re.search(r"\bC(7|8|9|10|11|12|13)\b|nobody ran|not a result|not results", ln):
                print(ln)
