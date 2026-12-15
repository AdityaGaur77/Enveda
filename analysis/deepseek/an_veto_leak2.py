import json
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for nm in ("an_veto_a_warm.json", "an_veto_a_cold.json", "an_veto_b_warm.json"):
    d = json.loads((W / nm).read_text(encoding="utf-8"))
    rows = d["rows"]
    inb = [r for r in rows if str(r["key"]) in [str(k) for k in r.get("base25", [])]]
    print(nm, "self in base25:", len(inb), "/", len(rows))
