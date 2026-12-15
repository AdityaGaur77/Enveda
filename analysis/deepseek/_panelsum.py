import json

import numpy as np

p = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\out_class3\channel_panel.json"
res = json.load(open(p, encoding="utf-8"))
print("molecules:", len(res))
gen = [r for r in res if r["generated"]]
print("generated:", len(gen))
ranks = [r["rank_in_channel"] for r in gen if r["rank_in_channel"]]
margins = [r["margin"] for r in gen if r["margin"] is not None]
fills = [r["fill_rank"] for r in gen]
print("ranks:", sorted(ranks))
print("margins:", [round(m, 2) for m in sorted(margins)])
print("would_rank1:", sum(r["would_rank1"] for r in gen), "/", len(gen))
print("fill ranks:", sorted(f for f in fills if f), "| none:", fills.count(None))
print("pct:", [round(r["s_pct"], 4) for r in gen])
