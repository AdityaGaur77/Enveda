import json, numpy as np
for dep in (100, 300):
    A = json.load(open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r5_analysis_%d.json" % dep))
    q = A["per_q"]
    pres = [x for x in q if x["truth_in"]]
    exp = np.mean([min(25, x["n"]) / x["n"] for x in pres])
    print("depth", dep, "n", len(q), "presence %.3f" % (len(pres) / len(q)),
          "cond random top25 %.3f" % exp, "uncond %.3f" % (exp * len(pres) / len(q)))
    f = A["arms"]["fused"]
    print("  fused top25 %.3f CI %s  top1 %.3f  top25a %.3f  mrr25a %.4f CI %s  median %.0f" % (
        f["top25"], f.get("top25_ci"), f["top1"], f["top25_all"], f["mrr25"], f.get("mrr25_ci"), f["median"]))
    for arm in ("v10", "v9", "cp", "v11", "san"):
        m = A["arms"][arm]
        print("   %-4s top25 %.3f mrr25a %.4f" % (arm, m["top25"], m["mrr25"]))
