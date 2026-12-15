"""Dump the full v69-fair0 knob line + PROMO/POP related knobs."""
import json
import re
from pathlib import Path

nb = json.loads(Path(r"C:/Users/adity/Downloads/Enveda/kaggle/v69-fair0/casmi26-v69-fair0.ipynb").read_text(encoding="utf-8"))
s = "".join(nb["cells"][3]["source"])
m = re.search(r"knobs: (\{.*?\})", s, re.S)
if m:
    print("KNOBS:", m.group(1))
for kw in ("PROMO", "POP_LAM", "FINAL_POP", "ICE_LAM", "GL_LAM", "PC_LAM", "MERGE"):
    for mm in re.finditer(kw, s):
        a, b = max(0, mm.start() - 200), min(len(s), mm.end() + 300)
        print("---", kw, "---")
        print(s[a:b].replace("\n", " | ")[:600])
        break
