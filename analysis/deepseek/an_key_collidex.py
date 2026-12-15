import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_key_bookkeeping.json").read_text(encoding="utf-8"))
for r in d["results"]:
    if r["population"] == "sim_hedge_merged_ok307":
        print(json.dumps(r["collision_examples"][:6], indent=1))
        print("n examples", len(r["collision_examples"]))
