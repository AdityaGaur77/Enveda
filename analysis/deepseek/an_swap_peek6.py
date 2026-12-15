"""Peek 6: dump p524 cells 40-42 (the GLACIER fusion cell + weak-group cells) key lines."""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

nb = json.load(open(r"C:/Users/adity/Downloads/Enveda/kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
cells = ["".join(c.get("source", [])) for c in nb["cells"]]
for i in (40, 41, 42):
    c = cells[i]
    lines = c.splitlines()
    print(f"===== cell {i} ({len(lines)} lines) =====")
    for j, l in enumerate(lines):
        if any(p in l for p in ("run_gl", "rerank_multi", "GL_SCORES", "gl_fuse", "GL_LAM", "ICE_LAM",
                                "0.825", "library_max", "weak", "LIB_TAU", "budget", "BUDGET",
                                "gl_items", "build_ice_input", "spectra", "T4", "seconds", "elapsed")):
            print(f"{j:4d}: {l[:170]}")
    print()
