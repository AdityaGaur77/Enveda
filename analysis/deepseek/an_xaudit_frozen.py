"""AN-XAUDIT: extract FROZEN_B64 from the p514-kz notebook and locate the engine-1 model code.

Writes the decoded notebook to analysis/deepseek/work/an_xaudit_frozen_0465.ipynb and prints:
- cell index / first line of every code cell
- the engine-1 cell(s): model checkpoints, ENG1_BANK, ranker pkl, train.parquet / library build
Run: py -3.14 -X utf8 analysis/deepseek/an_xaudit_frozen.py
"""
import base64
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
OUT = ROOT / "analysis/deepseek/work/an_xaudit_frozen_0465.ipynb"

nb = json.loads(NB.read_text(encoding="utf-8"))
frozen = None
for c in nb["cells"]:
    if c.get("cell_type") != "code":
        continue
    src = "".join(c.get("source", ""))
    m = re.search(r"FROZEN_B64\s*=\s*['\"]([A-Za-z0-9+/=]+)['\"]", src)
    if m:
        frozen = base64.b64decode(m.group(1))
        print("FROZEN_B64 found in a pinned-sources cell, bytes:", len(frozen))
        break
assert frozen is not None, "FROZEN_B64 not found"
OUT.write_bytes(frozen)
fnb = json.loads(frozen.decode("utf-8"))
print("frozen notebook cells:", len(fnb["cells"]))

KEYS = ("fpnet", "FPNet", "ENG1_BANK", "ranker", "train.parquet", "library", "lightgbm",
        "lgbm", "LGBM", "lambdarank", "pkl", "checkpoint", "fe_A", "fe_B", "fe_D", "full1")
for i, c in enumerate(fnb["cells"]):
    if c.get("cell_type") != "code":
        continue
    src = "".join(c.get("source", ""))
    first = src.strip().splitlines()[0][:110] if src.strip() else "<empty>"
    hits = sorted({k for k in KEYS if k in src})
    print(f"cell {i:3d} [{len(src):7d} ch] {first}")
    if hits:
        print(f"          keys: {hits}")
