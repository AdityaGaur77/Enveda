"""Dump the code cells of the exp365 'parent512' notebook and find the parent-spectrum cell."""
import json, re
from pathlib import Path

NB = Path(r"ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock"
          r"/casmi26-exp365-parent512-icegl065-r1lock.ipynb")
OUT = Path(r"analysis/deepseek/work/parent512")
OUT.mkdir(parents=True, exist_ok=True)

nb = json.loads(NB.read_text(encoding="utf-8"))
cells = nb["cells"]
print("cells", len(cells), "code", sum(c["cell_type"] == "code" for c in cells))
k = 0
for i, c in enumerate(cells):
    src = "".join(c.get("source", ""))
    if c["cell_type"] == "code":
        (OUT / f"c{k:02d}.py").write_text(src, encoding="utf-8")
        k += 1
    n_parent = len(re.findall(r"[Pp]arent", src))
    if n_parent:
        print(f"cell {i:2d} code={c['cell_type']:8s} chars={len(src):6d} parent-hits={n_parent:3d} "
              f"first={src.strip().splitlines()[0][:90] if src.strip() else ''}")

# list the parent hit lines in code cells only
print("\n--- parent lines in code cells ---")
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c.get("source", ""))
    for ln in src.splitlines():
        if re.search(r"[Pp]arent", ln):
            print(f"cell {i:2d}: {ln.strip()[:150]}")
