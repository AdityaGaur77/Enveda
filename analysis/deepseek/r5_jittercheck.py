import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
files = ("r5_analysis_300.json", "r5_analysis_300_all.json", "r5_analysis_300_deepall.json",
         "r5_analysis_300_deep300.json", "r5_analysis_100_all100.json", "r5_analysis_1000_1000.json")
for f in files:
    A = json.load(open(W + f))
    j = A["arms"]["jitter"]
    ja = A["arms"].get("jitter_arm", {})
    print("==", f, "jitter lam", j["lam"], "fit %.4f test %.4f" % (j["fit"], j["test"]))
    for k, v in ja.items():
        print("   %-6s clean_test %.4f jitter_test %.4f p90 %.4f delta %+.4f ratio %.1fx" % (
            k, v["clean_test"], v["jitter_test"], v["jitter_p90"], v["delta"],
            v["clean_test"] / j["test"] if j["test"] else 0))
    fz = A["arms"]["fused"]
    print("   fused mrr %.4f / jitter_test %.4f = %.1fx" % (fz["mrr25"], j["test"], fz["mrr25"] / j["test"]))
    print("   san mrr %.4f ratio %.1fx" % (A["arms"]["san"]["mrr25"], A["arms"]["san"]["mrr25"] / j["test"]))
