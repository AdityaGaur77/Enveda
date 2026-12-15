import json, glob, os
from pathlib import Path

def show_nb(path):
    nb = json.load(open(path, encoding="utf-8"))
    print(f"=== {path} ({len(nb['cells'])} cells) ===")
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        lines = [l for l in src.splitlines() if l.strip()]
        head = lines[0][:100] if lines else ""
        print(f"  {i:2d} [{c['cell_type']:4s}] ({len(src):6d}c): {head}")

show_nb("kaggle/p524/casmi26-p524.ipynb")
for p in sorted(glob.glob("ref_notebooks/1205/*/*.ipynb")):
    show_nb(p)
