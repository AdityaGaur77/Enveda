import json
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_veto_a_smoke.json").read_text())
for r in d["rows"]:
    print(r["key"], "n_rows", r["n_rows"], "n_analog", r["n_analog"], "base", len(r["base25"]),
          "trb", r["truth_rank_base"], "trm", r["truth_rank_merged"], "top1_mc", round(r["top1_mc"], 3),
          "truth_score", r["truth_score"])
    print("  cands", [(c["key"], round(c["score"], 3), round(c["a_mc"], 3), round(c["a_tan"], 3),
                       round(c["tan_top1"], 3)) for c in r["cands"][:3]])
    print("  base0", r["base_score"][0], r["base_a_mc"][0], r["base_a_tan"][0], r["base_tan_top1"][0],
          "base1", r["base_score"][1], r["base_a_mc"][1], r["base_a_tan"][1])
