"""Scan kaggle/p524 notebook cells for popularity / DocPrior / fusion code."""
import json
import re
from pathlib import Path

p = Path(r"C:/Users/adity/Downloads/Enveda/kaggle/p524/casmi26-p524.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
print("cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    s = "".join(c.get("source", []))
    low = s.lower()
    marks = []
    for kw in ("pop", "docprior", "doc_prior", "pubchem", "popular"):
        if kw in low:
            marks.append(kw)
    head = s.strip().splitlines()[:1]
    head = head[0][:90] if head else "(empty)"
    if marks:
        print(f"[{i}] {c['cell_type']:8s} len {len(s):6d} marks {marks} | {head}")
