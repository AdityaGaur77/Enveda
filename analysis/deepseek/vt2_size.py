import json
import os
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
src = (ROOT / "kaggle/p500/make_variant.py").read_text(encoding="utf-8")
m = re.search(r"PATCH_VT\s*=\s*(\{.*?\n\})", src, re.S)
print("PATCH_VT literal:", m.group(1) if m else "NOT FOUND")
print("'vt2' in PATCH_VT block:", bool(m and "'vt2'" in m.group(1)))

a = (ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb").stat().st_size
b = (ROOT / "analysis/deepseek/work/patch_vt2_check.ipynb").stat().st_size
print(f"nb before {a} B, after {b} B, delta {b - a} B, limit 1048576 -> ok={b < 1048576} ({b / 1048576:.1%})")

nb = json.loads((ROOT / "analysis/deepseek/work/patch_vt2_check.ipynb").read_text(encoding="utf-8"))
cell = nb["cells"][53]
s = "".join(cell["source"])
print("cell53 chars", len(s), "| has _vt2_src:", "_vt2_src = " in s, "| has [vt2] log:", "[vt2] molecules=" in s)
print("base64 blob still single-line length:", len(re.search(r"_VT_FILES = \{'vt_core\.py': '([A-Za-z0-9+/=]+)'", s).group(1)))
