from pathlib import Path
import ast
import json

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "analysis/deepseek/frozen_decoded.py").read_text(encoding="utf-8"))
cell = nb["cells"][34]
for node in ast.parse("".join(cell["source"])).body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CORE" for t in node.targets):
        text = ast.literal_eval(node.value)
        out = ROOT / "analysis/deepseek/big_depth_probe_core.py"
        out.write_text(text, encoding="utf-8")
        print(out)
        for i, line in enumerate(text.splitlines(), 1):
            if any(term in line for term in ["PC_N1", "def probe_one", "def worker", "def init_worker", "fp_bits", "zf =", "sc =", "order =", "promotion_evidence", "pop[idx]", "pc_mass", "pc_smiles"]):
                print(f"{i}: {line}")
