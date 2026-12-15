"""Peek 7: dump p524 cell 40 lines 140-238 verbatim (fusion + rerank tail)."""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

nb = json.load(open(r"C:/Users/adity/Downloads/Enveda/kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
cells = ["".join(c.get("source", [])) for c in nb["cells"]]
print("\n".join(f"{j:4d}: {l}" for j, l in enumerate(cells[40].splitlines()[140:238], start=140)))
