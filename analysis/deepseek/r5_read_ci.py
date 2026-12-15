import json
A = json.load(open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r5_analysis_300_deep300.json"))
for k in ("fused", "v10", "san"):
    m = A["arms"][k]
    print(k, "top25 %.3f CI %s top1 %.3f top5 %.3f median %.0f mrr25c %.4f CI %s" % (
        m["top25"], m.get("top25_ci"), m["top1"], m["top5"], m["median"], m["mrr25_present"], m.get("mrr25_ci")))
print("paired fused-san", A["arms"]["paired_fused_minus_san"])
print("jitter", A["arms"]["jitter"])
print("perm", A["arms"]["permutation"])
