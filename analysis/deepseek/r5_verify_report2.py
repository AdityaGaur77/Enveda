import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"

for f in ("r5_analysis_300_deepall.json", "r5_analysis_300_deep300.json",
          "r5_analysis_300_all.json", "r5_analysis_1000_1000.json"):
    A = json.load(open(W + f))
    M = A["meta"][0]
    print("==", f, "depth", A["depth"], "meta", M)
    for k in ("fused", "cp", "v10", "v9", "v11", "san"):
        m = A["arms"][k]
        print("  %-6s top1 %5.1f top5 %5.1f top25 %5.1f top60 %5.1f all25 %5.1f mrr %6.3f med %s ci25 %s" % (
            k, 100*m["top1"], 100*m["top5"], 100*m["top25"], 100*m["top60"],
            100*m["top25_all"], m["mrr25"], m["median"],
            [round(100*x,1) for x in m["top25_ci"]] if m.get("top25_ci") else None))
    print("  jitter", {kk: A["arms"]["jitter"][kk] for kk in ("lam", "fit", "test")})
    print("  perm", A["arms"]["permutation"])
    ja = A["arms"].get("jitter_arm")
    if ja:
        print("  jitter_arm", json.dumps(ja)[:600])
