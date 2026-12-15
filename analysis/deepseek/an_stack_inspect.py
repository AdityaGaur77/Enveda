import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")

for name in ["an_hedge_eval_sim.json", "an_full_warm.json", "an_full_cold.json"]:
    p = W / name
    d = json.loads(p.read_text(encoding="utf-8"))
    print("==", name, type(d), list(d)[:12] if isinstance(d, dict) else len(d))
    if "an_hedge" in name:
        k = list(d)[0]
        v = d[k]
        print(" keys", list(v))
        print(" test", json.dumps(v.get("test"))[:600])
        print(" ship_mrr25", v.get("ship_mrr25"), "fit", v.get("fit_choice"))
    else:
        print(" n_tasks", d.get("n_tasks"), "wall", d.get("wall_secs"), "base", d.get("base"))
        print(" summary keys", list(d.get("summary", {})))
        rows = d.get("rows", [])
        print(" rows", len(rows), "row0", {k: rows[0][k] for k in list(rows[0])[:8]} if rows else None)
        for c in ["shipped_cos4", "ins_pool1_25", "ins_pool4_25", "ins_full1", "ins_full4"]:
            if c in d.get("summary", {}):
                s = d["summary"][c]
                b = d.get("boot", {}).get(c, {}).get("vs_base", {}).get("mrr25", {})
                print("  ", c, "mrr25", round(s["mrr25"], 5), "d", round(b.get("mean", 0), 5),
                      "[", round(b.get("lo95", 0), 5), round(b.get("hi95", 0), 5), "]")
