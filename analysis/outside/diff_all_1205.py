import json, re, base64, lzma, glob

# 1. Exact cell diffs between p524, p524ga, p524sp, and ref_notebooks/1205/*
def get_code_cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

base = get_code_cells("kaggle/p524/casmi26-p524.ipynb")
base_set = set(base)
for p in ["kaggle/p524ga/casmi26-p524ga.ipynb", "kaggle/p524sp/casmi26-p524sp.ipynb"] + sorted(glob.glob("ref_notebooks/1205/*/*.ipynb")):
    cs = get_code_cells(p)
    diffs = [(i, len(s), s.splitlines()[0][:80] if s.splitlines() else "") for i, s in enumerate(cs) if s not in base_set]
    print(f"=== {p}: {len(cs)} code cells, {len(diffs)} differ from p524 ===")
    for i, ln, h in diffs:
        print(f"  code_idx {i:2d} ({ln:6d}c): {h}")
        if ln < 2000:
            print("    ---")
            print("\n".join("    "+l for l in cs[i].splitlines()[:30]))

# 2. Check kozykappa beyond-0-524 diff specifically (which lines changed in AN2/STRAT/overlay?)
koz = get_code_cells("ref_notebooks/1205/kozykappa_casmi26-beyond-0-524-late-stage-rerank-tuning/casmi26-beyond-0-524-late-stage-rerank-tuning.ipynb")
import difflib
for i, s in enumerate(koz):
    if s not in base_set:
        # find closest cell in base
        best_j = max(range(len(base)), key=lambda j: len(set(s.splitlines()) & set(base[j].splitlines())))
        print(f"\n--- Diff koz[{i}] vs p524[{best_j}] ---")
        for line in difflib.unified_diff(base[best_j].splitlines(), s.splitlines(), lineterm="", n=2):
            if line.startswith(("+", "-", "@@")):
                print(" ", line[:140])
