"""AN-STACKAUDIT leak probe part 1: does any shipped insertion carry the query's own metric key?

Reads the 307 dumped SIM lists (an_hedge_b_warm.json) and counts rows where the truth's own
f47 metric key is one of the 5 inserted 'new' slots (i.e. the cell inserted the query's own
structure), vs rows where the truth is present but not inserted.

Also checks the an_full warm bench: how often the model's own 25-list already contains the truth
(rank_model), which is the population where insertion is impossible (the cell dedupes canon).
"""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
rows = [r for r in d["rows"] if r.get("status", "ok") == "ok"]
own_inserted = 0
own_present = 0
base_present = 0
for r in rows:
    tid = r.get("truth_id")
    ids = [str(x) for x in r["ids25"]]
    kinds = r["kinds"]
    if tid in ids:
        own_present += 1
        if any(k == "new" and i == tid for k, i in zip(kinds, ids)):
            own_inserted += 1
        if any(k == "base" and i == tid for k, i in zip(kinds, ids)):
            base_present += 1
print("SIM rows", len(rows))
print(" truth metric present in 25-list", own_present)
print(" truth metric inserted as a NEW slot", own_inserted)
print(" truth metric already in base list", base_present)
print(" truth metric absent from 25-list", len(rows) - own_present)

for name in ("an_full_warm.json", "an_full_cold.json"):
    j = json.loads((W / name).read_text(encoding="utf-8"))
    rr = [r["rank_model"] for r in j["rows"]]
    ok = [x for x in rr if x is not None and x == x]
    print(name, "rows", len(rr), "rank_model present", len(ok),
          "rank_model<=25", sum(1 for x in ok if x <= 25),
          "rank_model==1", sum(1 for x in ok if x == 1))
