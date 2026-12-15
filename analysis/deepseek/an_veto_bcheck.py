"""B consistency: can a 'new' candidate be the truth when the truth is already in base-25?"""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_veto_b_warm.json").read_text(encoding="utf-8"))
rows = d["rows"]
print("rows", len(rows))
print("truth in base25:", sum(1 for r in rows if r["truth_rank_base"] > 0), "/", len(rows))
print("cand0 == truth_id:", sum(1 for r in rows if r["cands"] and r["cands"][0]["metric"] == r["truth_id"]))
print("any cand == truth_id:", sum(1 for r in rows if any(c["metric"] == r["truth_id"] for c in r["cands"])))
print("truth_id in base_ids:", sum(1 for r in rows if r["truth_id"] in r["base_ids"]))
dupe = [r for r in rows if any(c["metric"] == r["truth_id"] for c in r["cands"])
        and r["truth_id"] in r["base_ids"]]
print("rows where truth is BOTH in base and in cands:", len(dupe))
for r in dupe[:5]:
    print("  ", r["key"], "base_rank", r["truth_rank_base"],
          "cand idx", [i for i, c in enumerate(r["cands"]) if c["metric"] == r["truth_id"]])
