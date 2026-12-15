"""Build the parent-spectrum (parent512) patch for kaggle/p514-kz, without touching the real notebook.

The patch adds one feature to the VT tier cell (kz cell 27): `PS` = parent-spectrum evidence, the step that made
ishankarnick's 0.512 notebook (+0.001 over 0.511, our submission 59148816). Everything is written under
analysis/deepseek/work/parent512/; kaggle/p514-kz is only read.

Run: py -3.14 -X utf8 analysis/deepseek/parent512_patch.py
"""
import ast
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
KZ = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
KZ_META = ROOT / "kaggle/p514-kz/kernel-metadata.json"
E365 = ROOT / ("ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock/"
               "casmi26-exp365-parent512-icegl065-r1lock.ipynb")
OUT = ROOT / "analysis/deepseek/work/parent512"
OUT.mkdir(parents=True, exist_ok=True)
LIMIT = 1_048_576

# ---- 1. read both notebooks, find the VT cell and its _VT_FILES literal ------------------------------
kz = json.loads(KZ.read_text(encoding="utf-8"))
e365 = json.loads(E365.read_text(encoding="utf-8"))

def vt_cell(nb):
    return next(c for c in nb["cells"] if c["cell_type"] == "code" and "_VT_FILES" in "".join(c["source"]))

kzc, e5c = vt_cell(kz), vt_cell(e365)
old_cell = kzc["source"] if isinstance(kzc["source"], str) else "".join(kzc["source"])

def files_literal(cell_text):
    """Return (start, end, dict) of the `_VT_FILES = {...}` literal inside the cell text."""
    i = cell_text.index("_VT_FILES = {")
    j = i + len("_VT_FILES = ")
    depth = 0
    for k in range(j, len(cell_text)):
        if cell_text[k] == "{":
            depth += 1
        elif cell_text[k] == "}":
            depth -= 1
            if depth == 0:
                end = k + 1
                break
    return i, end, ast.literal_eval(cell_text[j:end])

s, e, old_files = files_literal(old_cell)
assert old_files.keys() == {"vt_core.py", "vt_runner.py", "vt_kit_features.py", "vt_kit_model.py"}
_, _, new_files_b64 = files_literal(e5c["source"] if isinstance(e5c["source"], str) else "".join(e5c["source"]))
new_files = {}
for name, val in new_files_b64.items():
    new_files[name] = (base64.b64decode(val).decode("utf-8")
                       if not val.lstrip().startswith(('"""', "import", "#")) else val)
# the two kit modules are byte-identical; keep kz's literal text for them
assert new_files["vt_kit_features.py"] == old_files["vt_kit_features.py"]
assert new_files["vt_kit_model.py"] == old_files["vt_kit_model.py"]
changed_modules = {n: (old_files[n], new_files[n]) for n in ("vt_core.py", "vt_runner.py")}

# ---- 2. the two small edits -------------------------------------------------------------------------
OLD_CFG = ("VT_CFG = {'BUDGET_S': 6000, 'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], "
           "['casmi-scorer-x1full/**/final_model.pt', 0.375], [os.path.join(str(globals().get('OURS_BUNDLE', "
           "'/missing_ours_bundle')), 'final_model.pt'), 0.15]], 'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, "
           "'LP': 'vt_lp_e1.npy'}")
NEW_CFG = OLD_CFG[:-1] + ", 'PS': {'w': 1.0, 'minm': 4, 'gate': False}}"

OLD_NPL = ("    if cfg.get('NPL'):                         # natural-product prior weights (glob below /kaggle/input)\n"
           "        cfg['NPL'] = _vt_find(cfg['NPL']); print('[vt] np prior', cfg['NPL'], flush=True)")
NEW_NPL = OLD_NPL + (
    "\n"
    "    if cfg.get('PS'):                          # parent-spectrum evidence: parent pool pid per tier row + the competition's train spectra\n"
    "        _ps = dict(cfg['PS']); _ps['pid'] = _vt_find('vt_pid.npy'); _ps['train'] = os.path.join(comp, 'train.parquet')\n"
    "        assert os.path.isfile(_ps['train']), _ps['train']; cfg['PS'] = _ps; print('[vt] parent spectra', _ps, flush=True)")

# ---- 3. rebuild the _VT_FILES literal with the two new modules ---------------------------------------
def make_literal(files):
    return "_VT_FILES = {" + ", ".join(f"{k!r}: {v!r}" for k, v in files.items()) + "}"

rebuilt_old = make_literal(old_files)
assert ast.literal_eval(rebuilt_old.split(" = ", 1)[1]) == old_files          # re-encoding is faithful
new_literal = make_literal(new_files)
assert ast.literal_eval(new_literal.split(" = ", 1)[1]) == new_files

# ---- 4. apply, checking every old occurs exactly once and every new is absent -------------------------
new_cell = old_cell
edits = [
    ("_VT_FILES literal", old_cell[s:e], new_literal),
    ("VT_CFG", OLD_CFG, NEW_CFG),
    ("PS loader", OLD_NPL, NEW_NPL),
]
report = []
for name, old, new in edits:
    n_old = new_cell.count(old)
    n_new = new_cell.count(new)
    assert n_old == 1, (name, "old x", n_old)
    assert n_new == 0, (name, "new already present x", n_new)
    new_cell = new_cell.replace(old, new, 1)
    report.append((name, len(old), len(new), hashlib.sha256(old.encode()).hexdigest()[:16],
                   hashlib.sha256(new.encode()).hexdigest()[:16]))
assert new_cell != old_cell

# ---- 5. compile checks ------------------------------------------------------------------------------
ast.parse(new_cell)
for n, (_, src) in changed_modules.items():
    ast.parse(src)
for n, src in new_files.items():
    ast.parse(src)

# ---- 6. write the patched notebook + metadata, measure size -----------------------------------------
patched = json.loads(json.dumps(kz))
patched_cell = vt_cell(patched)
patched_cell["source"] = new_cell
blob = json.dumps(patched, separators=(",", ":"), ensure_ascii=False)
out_nb = OUT / "casmi26-p514-kz-parent512.ipynb"
out_nb.write_text(blob, encoding="utf-8", newline="")

meta = json.loads(KZ_META.read_text(encoding="utf-8"))
assert "ishankarnick/casmi26-vtpid" not in meta["dataset_sources"]
meta["dataset_sources"].append("ishankarnick/casmi26-vtpid")
out_meta = OUT / "casmi26-p514-kz-parent512.metadata.json"
out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

size = out_nb.stat().st_size
delta = size - KZ.stat().st_size
assert size < LIMIT, (size, LIMIT)

# ---- 7. whole-notebook checks ------------------------------------------------------------------------
again = json.loads(out_nb.read_text(encoding="utf-8"))
assert len(again["cells"]) == len(kz["cells"])
diff_cells = [i for i, (a, b) in enumerate(zip(kz["cells"], again["cells"]))
              if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)]
bad = []
for i, c in enumerate(again["cells"]):
    if c["cell_type"] != "code":
        continue
    try:
        ast.parse("".join(c["source"]))
    except SyntaxError as ex:
        bad.append((i, ex))

lines = []
lines.append(f"kz notebook        : {KZ.stat().st_size:,} bytes")
lines.append(f"patched notebook   : {size:,} bytes  (+{delta:,})  limit {LIMIT:,}  headroom {LIMIT - size:,}")
lines.append(f"cells              : {len(kz['cells'])} -> {len(again['cells'])}; changed cell indices {diff_cells}")
lines.append(f"code cells that fail to parse: {bad}")
lines.append("")
lines.append("edits (old x1, new x0):")
for name, lo, ln, ho, hn in report:
    lines.append(f"  {name:18s} old {lo:6,} chars sha {ho}  ->  new {ln:6,} chars sha {hn}")
lines.append("")
for n, (a, b) in changed_modules.items():
    lines.append(f"module {n}: {len(a):,} -> {len(b):,} chars, sha old {hashlib.sha256(a.encode()).hexdigest()[:16]} "
                 f"new {hashlib.sha256(b.encode()).hexdigest()[:16]}")
lines.append("")
lines.append("patched VT_CFG line:")
lines.append([l for l in new_cell.splitlines() if l.startswith("VT_CFG")][0])
txt = "\n".join(lines)
(OUT / "patch_report.txt").write_text(txt, encoding="utf-8")
print(txt)
