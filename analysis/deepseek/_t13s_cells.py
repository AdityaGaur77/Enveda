import json
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for name in ("p531wcap", "p531r2w", "p531r2b"):
    p = next((ROOT / f"kaggle/{name}").glob("*.ipynb"))
    nb = json.loads(p.read_text(encoding="utf8"))
    print("=" * 20, name, p.name, "cells", len(nb["cells"]))
    for i, c in enumerate(nb["cells"]):
        s = "".join(c.get("source", []))
        head = s.strip().splitlines()[0][:90] if s.strip() else ""
        print(i, c["cell_type"], len(s), head)
