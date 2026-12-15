import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f, dep in (("r5_analysis_300_all.json", 300), ("r5_analysis_300_deepall.json", 300),
               ("r5_analysis_100_all100.json", 100)):
    A = json.load(open(W + f))
    print("==", f, "depth", A["depth"], "n", len(A["per_q"]),
          "presence %.3f" % (sum(1 for q in A["per_q"] if q["truth_in"]) / len(A["per_q"])))
    for k in ("fused", "v10", "san"):
        m = A["arms"][k]
        print("  %-5s top1 %.3f top5 %.3f top25 %.3f CI %s top60 %.3f median %.0f mrr25(all) %.4f CI %s" % (
            k, m["top1"], m["top5"], m["top25"], m.get("top25_ci"), m["top60"], m["median"],
            m["mrr25"], m.get("mrr25_ci")))
    print("  jitter", A["arms"]["jitter"], "perm", A["arms"]["permutation"])
    print("  arm jitter:", {k: round(v["delta"], 4) for k, v in A["arms"]["jitter_arm"].items()})
