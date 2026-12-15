import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
print("keys", list(d.keys()))
print("n rows", len(d["rows"]))
r = d["rows"][0]
print("row keys", list(r.keys()))
print(json.dumps(r, indent=1)[:1500])
print("statuses", {s: sum(x.get("status") == s for x in d["rows"]) for s in {x.get("status") for x in d["rows"]}})
