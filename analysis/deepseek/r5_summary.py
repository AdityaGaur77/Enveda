import json, glob, os
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f in sorted(glob.glob(W + "r5_analysis_*.json")):
    A = json.load(open(f))
    M = A["meta"][0]
    fz = A["arms"]["fused"]
    print("%-34s depth %4d n_done %4d fused top1 %5.1f top25 %5.1f ci %s all25 %5.1f mrr %.3f med %s top5 %5.1f top60 %5.1f" % (
        os.path.basename(f), A["depth"], M.get("n_done", -1),
        100*fz["top1"], 100*fz["top25"],
        [round(100*x,1) for x in fz["top25_ci"]] if fz.get("top25_ci") else None,
        100*fz["top25_all"], fz["mrr25"], fz["median"], 100*fz["top5"], 100*fz["top60"]))
    print("   meta keys", [k for k in M.keys() if k not in ("timings",)], "n_present", M.get("n_present"), "minn", M.get("minn"), "exclude", M.get("exclude"))
