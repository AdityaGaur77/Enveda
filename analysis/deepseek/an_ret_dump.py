"""Dump the analog retrieval helpers from the p514-analog notebook (read-only inspection)."""
import json
from pathlib import Path

NB = Path(r"C:\Users\adity\Downloads\Enveda\kaggle\p514-analog\casmi26-p514-analog.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
for c in nb["cells"]:
    src = "".join(c["source"])
    if "def library_raw_edges" in src or "def select_library_edges" in src:
        open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_ret_cell.py", "w", encoding="utf-8").write(src)
        print("saved", len(src), "chars; functions:",
              [ln.strip() for ln in src.splitlines() if ln.strip().startswith("def ")])
        break
