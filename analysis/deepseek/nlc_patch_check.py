"""Verify the one-change NLC patch for kaggle/p514-kz/casmi26-p514-kz.ipynb.

old = the VT cell's first line (the '# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) =====' anchor).
new = the Family-B NLC cell verbatim (exp365 c30: NLC_ON=True, NLC_W=1.0, NLC_RANK1=False = rank 1 NOT locked,
the configuration measured in p514_bench6.py) + the old anchor, i.e. the NLC stage runs after E180X and before
the VT tier, exactly its Family-B position.
"""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
NLC_SRC = (ROOT / "analysis/deepseek/p514/work/casmi26-exp365-parent512-icegl065-r1lock/c30.py").read_text(encoding="utf-8")
OLD = "# ===== VIRTUAL NATURAL-PRODUCT TIER (casmi26-vt0) =====\n"
NEW = NLC_SRC.rstrip("\n") + "\n\n\n" + OLD

nb = json.loads(NB.read_text(encoding="utf-8"))
code = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
whole = "\n@@\n".join(code)
n_all, n_cells = whole.count(OLD), sum(s.count(OLD) for s in code)
print(f"old occurrences: whole-notebook text {n_all}, per-cell sum {n_cells} (must both be 1)")
assert n_all == 1 and n_cells == 1
assert NEW not in whole, "new already present?"
assert "NLC_ON = True" in NEW and "NLC_RANK1 = False" in NEW

hit = [i for i, s in enumerate(code) if OLD in s]
print("VT cell (code-cell index):", hit)
patched = code[hit[0]].replace(OLD, NEW)
try:
    compile(patched, "patched_vt_cell", "exec")
    print("patched VT cell compiles OK")
except SyntaxError as e:
    print("PATCHED CELL DOES NOT COMPILE:", e)
    raise
for i, s in enumerate(code):
    try:
        compile(s if i != hit[0] else patched, f"cell{i}", "exec")
    except SyntaxError as e:
        print(f"cell {i} does not compile: {e}")
        raise
print("all code cells compile")
import re
gates = re.findall(r"NLC_(?:ON|W|RANK1|LEAD_MAX|LIB_TAU|CAP_S)\s*=\s*[^#\n]+", NLC_SRC)
print("NLC config carried by the patch:", [g.strip() for g in gates[:6]])
json.dump(dict(old=OLD, new=NEW, old_count=n_all, vt_cell_index=hit[0], compiles=True),
          open(ROOT / "analysis/deepseek/out_class3/nlc_patch.json", "w"), indent=1)
print("wrote out_class3/nlc_patch.json")
