from pathlib import Path
import json

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
nb = json.loads((ROOT / "analysis/deepseek/frozen_decoded.py").read_text(encoding="utf-8"))
out = ROOT / "analysis/deepseek/frozen_decoded_cells.txt"
parts = []
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if i in (26, 32, 34, 39, 41, 43, 45, 47, 48, 49, 52, 53):
        parts.append(f"\n===== FROZEN CELL {i} ({cell['cell_type']}) =====\n{src}")
out.write_text("\n".join(parts), encoding="utf-8")
print(out)
