"""Decode the pinned a511 pipeline into analysis/deepseek/frozen_decoded.py."""
from pathlib import Path
import ast
import base64
import gzip
import json

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb_path = ROOT / "kaggle/a511-nist/casmi26-a511-nist.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))
cell = nb["cells"][12]
source = "".join(cell["source"])
assign = next(
    node for node in ast.parse(source).body
    if isinstance(node, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "FROZEN_B64" for t in node.targets)
)
payload = base64.b64decode(ast.literal_eval(assign.value))
try:
    text = gzip.decompress(payload).decode("utf-8")
except (OSError, UnicodeDecodeError):
    text = payload.decode("utf-8")
out = ROOT / "analysis/deepseek/frozen_decoded.py"
out.write_text(text, encoding="utf-8")
frozen = json.loads(text)
print("decoded", len(payload), "bytes ->", out, "cells", len(frozen["cells"]))
for i, c in enumerate(frozen["cells"]):
    src = "".join(c.get("source", []))
    if any(term in src for term in ["PC_N1", "pc_fp", "probe_one", "pc_mass", "pool_popularity", "POP_LAM", "pc_ik14"]):
        print("MATCH cell", i, c["cell_type"], src.splitlines()[0][:140])
