"""Extract the frozen notebook's metric_identity and analog functions."""
import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
OUT = ROOT / "analysis/deepseek/work/aa_nb"

cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
OUT.mkdir(parents=True, exist_ok=True)
for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    for pat, name in [
        ("def metric_identity", "metric_identity"),
        ("def load_library", "load_library"),
        ("def library_raw_edges", "library_raw_edges"),
        ("def select_library_edges", "select_library_edges"),
        ("def network_scores_net", "network_scores_net"),
    ]:
        if pat in src:
            p = OUT / f"{name}_{i}.py"
            p.write_text(src, encoding="utf-8")
            print(i, name, len(src))
