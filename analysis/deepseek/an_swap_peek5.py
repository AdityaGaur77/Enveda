"""Peek 5: locate GLACIER cells / run_gl / library_max in the p524 notebook."""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

nb = json.load(open(r"C:/Users/adity/Downloads/Enveda/kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
cells = ["".join(c.get("source", [])) for c in nb["cells"]]
print("n cells:", len(cells))
for i, c in enumerate(cells):
    marks = []
    for pat in ("run_gl", "gl_fuse", "GLACIER", "glacier", "library_max", "0.825", "rerank_multi", "ICE_LAM", "GL_LAM", "gl_scores", "GL_SCORES"):
        if pat in c:
            marks.append(pat)
    if marks:
        first = c.strip().splitlines()[0][:100] if c.strip() else ""
        print(f"cell {i:3d} [{', '.join(sorted(set(marks)))}] :: {first}")
