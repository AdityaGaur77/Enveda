import json
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = json.loads((W / "ag_buckets2.json").read_text())
print("buckets n/mrr/loss:", b["n"], b["mrr"], b["loss"])
for k, v in b["buckets"].items():
    print(" ", k, v.get("n"), v.get("share_of_loss"), v.get("ci_mass"))
print("C_split:", b.get("C_split"))
r = json.loads((W / "ag_c_rules.json").read_text())
for x in r["rules"][:3]:
    print("rule:", x["rule"], x["fires"], x["W"], x["L"], round(x["d"], 4), [round(c, 4) for c in x["ci"]])
f = json.loads((W / "ag_final.json").read_text())
print("halves:", {k: (v["fires"], v["W"], v["L"], round(v["d"], 4)) for k, v in f.items()})
i = json.loads((W / "ag_ideas.json").read_text())["ideas"]
print("view:", {k: (i[k]["fires"], i[k]["W"], i[k]["L"], round(i[k]["d"], 4)) for k in i if "view" in k})
p = json.loads((W / "ag_pol.json").read_text())
print("pol primary:", p["primary (both views)"])
c = json.loads((W / "ag_cascade.json").read_text())
print("cascade:", [(s["rule"], s["fires"], s["W"], s["L"], round(s["step"], 4), round(s["mrr"], 4)) for s in c["steps"]])
print("residual:", round(c["residual_loss"], 4), round(c["residual_share"], 3))
