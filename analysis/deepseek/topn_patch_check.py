"""Verify the one-change top-40 + lambda patch for kaggle/p514-kz/casmi26-p514-kz.ipynb.

OLD is derived from the notebook itself (the fusion cell's rerank-phase block, from the 16-space-indent
'_top25 = _cands[:25]' line through the tail-splice line) and must occur exactly once.
NEW = the same block with: window 40, formulas extended for ranks 26-40, rerank top_n=40, lambda [0.5, 1.0]
(the lam_leak GO lambda), tail splice at 40. Ranks 26-40 carry no model scores (the runner input is built
from the top-25 groups) - exactly the 't40m [0.5,1.0] mask' arm measured in topn_run.py.
"""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"

nb = json.loads(NB.read_text(encoding="utf-8"))
code = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
whole = "\n@@\n".join(code)

# ---- locate the rerank-phase block in the fusion cell
start_anchor = "\n                _top25 = _cands[:25]\n"
end_anchor = "_new_preds.append(_sep.join(_reordered + _cands[25:]))\n"
si = whole.find(start_anchor)
assert si >= 0, "start anchor not found"
ei = whole.find(end_anchor, si)
assert ei >= 0, "end anchor not found"
ei += len(end_anchor)
OLD = whole[si + 1:ei]                      # strip the leading newline used for the search
print("OLD block (%d chars):" % len(OLD))
print("\n".join(OLD.splitlines()[:4]) + "\n    ...")
n_all = whole.count(OLD)
n_cells = sum(s.count(OLD) for s in code)
print(f"old occurrences: whole-notebook {n_all}, per-cell sum {n_cells} (must both be 1)")
assert n_all == 1 and n_cells == 1

# ---- build NEW from OLD with three targeted edits
NEW = OLD
a1 = "                _top25 = _cands[:25]\n                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))\n"
assert a1 in NEW
NEW = NEW.replace(a1,
                  "                _top25 = _cands[:40]\n"
                  "                _fms = _formulas_by_mid.get(_mid, [''] * len(_top25))\n"
                  "                if len(_fms) < len(_top25):   # ranks 26-40 have no stored formula yet\n"
                  "                    _fms = _fms + [_fm40(s) for s in _top25[len(_fms):]]\n")
a2 = "[0.5, 0.5], top_n=25, min_covered=2)"
assert NEW.count(a2) == 1
NEW = NEW.replace(a2, "[0.5, 1.0], top_n=40, min_covered=2)")
a3 = "_new_preds.append(_sep.join(_reordered + _cands[25:]))"
assert a3 in NEW
NEW = NEW.replace(a3, "_new_preds.append(_sep.join(_reordered + _cands[40:]))")

# helper the extended formulas need (defined once, just above the molecule loop)
helper = ("            def _fm40(s):\n"
          "                from rdkit import Chem as _Ch40\n"
          "                from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _cf40\n"
          "                _m40 = _Ch40.MolFromSmiles(s)\n"
          "                return _cf40(_m40) if _m40 is not None else ''\n")
loop_anchor = "            _new_preds, _n_reranked, _n_r1_moved = [], 0, 0\n"
assert whole.count(loop_anchor) == 1
NEW_FULL = None

hit = [i for i, s in enumerate(code) if OLD in s]
print("fusion cell (code-cell index):", hit)
patched = code[hit[0]].replace(OLD, NEW).replace(loop_anchor, helper + loop_anchor)
try:
    compile(patched, "patched_fusion_cell", "exec")
    print("patched fusion cell compiles OK")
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
out = dict(old=OLD, new=NEW, new_with_helper=helper + NEW, old_count=n_all,
           cell_index=hit[0], compiles=True,
           summary="window 25->40 + formulas for 26-40 + top_n=40 + lambda [0.5, 1.0] + tail splice 40")
json.dump(out, open(ROOT / "analysis/deepseek/out_class3/topn_patch.json", "w"), indent=1)
print("wrote out_class3/topn_patch.json")
print("\nNEW block:\n" + NEW)
