"""Find where the kz notebook gets its neural model bundles and what globals exist by cell 30."""
import json
import re
from pathlib import Path

p = Path("analysis/deepseek/casmi26-p514-kz.analog.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"]]

pats = ["OURS_BUNDLE", "BUNDLE", "final_model", "model.pt", "torch.load", "VT_CFG", "NEURAL"]
for pat in pats:
    print("==", pat)
    for i, src in enumerate(cells):
        for m in re.finditer(re.escape(pat), src):
            a, b = max(0, m.start() - 100), min(len(src), m.end() + 140)
            print(f"  [cell {i}] ...{src[a:b]}".replace("\n", " | "))
            break
