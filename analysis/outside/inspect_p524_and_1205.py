import json, glob
from pathlib import Path

nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
print("=== p524 cells 33..44 ===")
for i in range(33, len(nb["cells"])):
    c = nb["cells"][i]
    print(f"\n--- CELL {i} ({c['cell_type']}) ---")
    print("".join(c["source"])[:2500])

print("\n=== 1205 notebooks tail cells ===")
for p in sorted(glob.glob("ref_notebooks/1205/*/*.ipynb")):
    n2 = json.load(open(p, encoding="utf-8"))
    print(f"\n>>> {p} ({len(n2['cells'])} cells) <<<")
    for idx in range(max(0, len(n2["cells"])-6), len(n2["cells"])):
        s = "".join(n2["cells"][idx]["source"])
        lines = [l for l in s.splitlines() if l.strip()]
        head = lines[0][:100] if lines else ""
        print(f"  {idx:2d} [{n2['cells'][idx]['cell_type']:4s}] ({len(s):5d}c): {head}")
