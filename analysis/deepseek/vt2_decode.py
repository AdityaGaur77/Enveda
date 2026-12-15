import importlib.util, base64, sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work"

# The cell is safe enough to exec? No: it runs at import. Parse the literal instead.
src = (OUT / "a511_cell53.py").read_text(encoding="utf-8")
import ast
tree = ast.parse(src)
vals = {}
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id in ("_VT_FILES", "VT_RULE", "VT_CFG"):
                vals[t.id] = ast.literal_eval(node.value)

print("keys", list(vals["_VT_FILES"]))
for name, b64 in vals["_VT_FILES"].items():
    data = base64.b64decode(b64)
    p = OUT / name
    p.write_bytes(data)
    print(name, len(data), "->", p)
print("VT_RULE", vals["VT_RULE"])
print("VT_CFG", vals["VT_CFG"])
