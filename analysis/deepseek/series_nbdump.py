"""Dump kz notebook code cells to analysis/deepseek/work/series_cells/."""
import json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
OUT = ROOT / "analysis/deepseek/work/series_cells"
OUT.mkdir(parents=True, exist_ok=True)
nb = json.loads(NB.read_text(encoding="utf-8"))
cs = [c for c in nb["cells"] if c["cell_type"] == "code"]
lines = []
for i, c in enumerate(cs):
    src = "".join(c["source"])
    (OUT / f"c{i:02d}.py").write_text(src, encoding="utf-8")
    lines.append(f"{i:02d} {len(src):6d} {' '.join(src.split())[:130]}")
(OUT / "_index.txt").write_text("\n".join(lines), encoding="utf-8")
print(len(cs), "code cells")
print("\n".join(lines))
