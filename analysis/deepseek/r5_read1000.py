import json
A = json.load(open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r5_analysis_1000_1000.json"))
for k in ("fused", "cp", "san"):
    m = A["arms"][k]
    print(k, "top25 %.3f CI %s top1 %.3f median %.0f mrr25 %.4f CI %s" % (
        m["top25"], m.get("top25_ci"), m["top1"], m["median"], m["mrr25"], m.get("mrr25_ci")))
P = json.load(open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r5_pricing_1000.json"))
print("pricing 1000 best", P["best"], "tau", P["tau"])
best = [c for c in P["curve"] if c["k"] in (22,)]
print("k22", best)
