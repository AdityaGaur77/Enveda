import json
import re
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
p = next((ROOT / "kaggle/p531wcap").glob("*.ipynb"))
nb = json.loads(p.read_text(encoding="utf8"))
pat = re.compile(r"ms2|mzs|frag_rescore|_C2_E160_STATE|import frag|its\b")
for i, c in enumerate(nb["cells"]):
    s = "".join(c.get("source", []))
    hits = [ln.strip()[:120] for ln in s.splitlines() if pat.search(ln)]
    if hits:
        print("=== cell", i, len(hits))
        for h in hits[:14]:
            print("   ", h)
