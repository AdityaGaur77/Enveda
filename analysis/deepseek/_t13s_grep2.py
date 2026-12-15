import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
p = next((ROOT / "kaggle/p531wcap").glob("*.ipynb"))
nb = json.loads(p.read_text(encoding="utf8"))
pat = re.compile(r"test\.parquet|COMP\b|submission\.csv|_C2_E160_STATE|ms2_mzs|import frag|frag_rescore|from casmi|_v66ag_body")
for i, c in enumerate(nb["cells"]):
    s = "".join(c.get("source", []))
    hits = [ln.strip()[:110] for ln in s.splitlines() if pat.search(ln)]
    if hits:
        print("=== cell", i, len(hits))
        for h in hits[:8]:
            print("   ", h)
