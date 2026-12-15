import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_key_evidence.json").read_text(encoding="utf-8"))
want = {"NLIVZMSIOYCGNJ", "OFDZAKBIJSOTDY", "YGTZAWQTXGGNMY", "XARMYQRXUOOKTL", "MRUNOWWCFGFQIB"}
for row in d["rows"]:
    if row["key"] not in want:
        continue
    out = {"key": row["key"]}
    for scen in ("warm", "cold"):
        for p in ("1", "4"):
            q = row["scenarios"].get(scen, {}).get("powers", {}).get(p)
            if q:
                out[f"{scen}{p}"] = dict(size=q["truth_group_size"], scores=q["truth_variant_scores"],
                                         spread=max(q["truth_variant_scores"]) - min(q["truth_variant_scores"]))
    print(json.dumps(out))
