"""Peek 4: p524 CFG knobs (GL_ALLCAND, GL_BUDGET, GL_LAM, LIB_TAU, ICE_LAM) + STRAT/weak refs."""
import json
import re

nb = json.load(open(r"C:/Users/adity/Downloads/Enveda/kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
cells = ["".join(c.get("source", [])) for c in nb["cells"]]
txt = "\n".join(cells)
for pat in ("GL_ALLCAND", "GL_BUDGET", "GL_LAM", "LIB_TAU", "ICE_LAM", "GL_CE_MODE", "GL_INSTR", "GL_ADDUCTS"):
    for i, line in enumerate(txt.splitlines()):
        if pat in line and not line.strip().startswith("#"):
            print(line.strip()[:160])
    print("---")
# find the CFG definition cell
for i, c in enumerate(cells):
    if "GL_ALLCAND" in c:
        print(f"cell {i} defines GL_ALLCAND; first 60 lines:")
        print("\n".join(c.splitlines()[:60]))
        break
