"""Read-only extraction of p531r2w cells relevant to final-list identity handling."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "kaggle/p531r2w/casmi26-p531r2w.ipynb"
OUT = ROOT / "analysis/deepseek/work/t12_slots_cells"
OUT.mkdir(parents=True, exist_ok=True)
nb = json.loads(NB.read_text(encoding="utf8"))
needles = ("ENABLE_K14_DEDUP", "Metric-Exact", "def _to_k14", "def _c2", "SUBMISSION READY", "submission_pre_c2probe")
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    first = next((x.strip() for x in src.splitlines() if x.strip()), "")
    print(f"{i:02d} {cell.get('cell_type', ''):8s} {len(src):6d} {first[:130]}")
    if cell.get("cell_type") == "code":
        (OUT / f"cell_{i:02d}.py").write_text(src, encoding="utf8")
        print(f"     -> {OUT / f'cell_{i:02d}.py'}")
print("cells", len(nb["cells"]))
