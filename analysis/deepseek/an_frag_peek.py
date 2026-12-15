import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

for j in ("analog_deployed_w4.json", "an_cold_enveda.json", "an_cold2.json"):
    p = W / j
    if not p.exists():
        print(j, "missing")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    m = d["metrics"]
    merge = d["mrr5_merge"]
    top = sorted(merge.items(), key=lambda kv: -kv[1])[:6]
    print(j, "n", d["n_tasks"], "pow", d.get("pow"))
    print("   base mrr5", {k: round(v["mrr5"], 5) for k, v in m.items()})
    print("   top merge", [(k, round(v, 5)) for k, v in top])
    print("   m4(0.5): amean", round(merge.get("rank_m4_amean", -1), 5),
          "amax", round(merge.get("rank_m4_amax", -1), 5),
          "m5 amean", round(merge.get("rank_m5_amean", -1), 5))
    print("   rank_amean mrr25", round(merge.get("rank_amean", -1), 5),
          "top1", round(m["rank_model"]["top1"], 3))
