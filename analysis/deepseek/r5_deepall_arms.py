import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
A = json.load(open(W + "r5_analysis_300_deepall.json"))
for k in ("fused", "cp", "v10", "v9", "v11", "san"):
    m = A["arms"][k]
    print("%-6s top1 %5.1f top5 %5.1f top25 %5.1f ci %s top60 %5.1f all25 %5.1f mrr %.4f med %s" % (
        k, 100*m["top1"], 100*m["top5"], 100*m["top25"],
        [round(100*x,1) for x in m["top25_ci"]] if m.get("top25_ci") else None,
        100*m["top60"], 100*m["top25_all"], m["mrr25"], m["median"]))
print("paired", A["arms"].get("paired_fused_minus_san"))
