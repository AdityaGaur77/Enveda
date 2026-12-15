import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"

def show(tag, path, keys=("fused", "cp", "v10", "v9", "v11", "san")):
    A = json.load(open(W + path))
    M = A["meta"][0] if isinstance(A["meta"], list) else A["meta"]
    print("==", tag, "n=%d present=%d" % (M.get("n", -1), M.get("n_present", -1)), "depth", A["depth"])
    for k in keys:
        m = A["arms"].get(k)
        if not m:
            continue
        print("  %-7s top1 %5.1f top25 %5.1f [%5.1f,%5.1f] all25 %5.1f mrr %6.3f [%6.3f,%6.3f] med %s top5 %5.1f top60 %5.1f" % (
            k, 100*m["top1"], 100*m["top25"],
            100*m["top25_ci"][0] if m.get("top25_ci") else -1,
            100*m["top25_ci"][1] if m.get("top25_ci") else -1,
            100*m["top25_all"], m["mrr25"],
            m["mrr25_ci"][0] if m.get("mrr25_ci") else -1,
            m["mrr25_ci"][1] if m.get("mrr25_ci") else -1,
            m["median"], 100*m["top5"], 100*m["top60"]))
    print("  random analytic", A["arms"]["random_analytic"])
    print("  permutation", A["arms"]["permutation"])
    j = A["arms"]["jitter"]
    print("  jitter keys", list(j.keys()))
    print("  jitter", {kk: j[kk] for kk in list(j.keys())[:14]})

show("300 deep300", "r5_analysis_300_deep300.json")
show("300 all", "r5_analysis_300_all.json")
show("100 all100", "r5_analysis_100_all100.json")
show("1000", "r5_analysis_1000_1000.json")

for depth in (100, 300, 1000):
    P = json.load(open(W + "r5_pricing_%d.json" % depth))
    k22 = [c for c in P["curve"] if c["k"] == 22][0]
    print("pricing", depth, "k22 net %+.4f gain %+.4f loss %+.4f class3 %+.4f rho %.3f" % (
        k22["net"], k22["gain"], k22["loss"], k22["net_class3"], k22["rho"]), "tau", P.get("tau"), "best", P.get("best"))
