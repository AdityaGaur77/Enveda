from pathlib import Path
import ast
import json

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "analysis/deepseek/frozen_decoded.py").read_text(encoding="utf-8"))
cell = nb["cells"][34]
src = "".join(cell["source"])
for node in ast.parse(src).body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "V17_PATCH" for t in node.targets):
        text = ast.literal_eval(node.value)
        out = ROOT / "analysis/deepseek/big_depth_v17_patch.py"
        out.write_text(text, encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if any(term in line for term in ["pop", "POP", "fz", "score", "probe_one"]):
                print(f"{i}: {line}")
        print("wrote", out)
