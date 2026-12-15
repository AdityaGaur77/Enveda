import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
O = json.load(open(W + "brsig_price_final.json"))
for mode in ("six", "sangl"):
    print("===", mode)
    for g in ("REF_N44", "S1_only", "S1_any_only", "S2_only", "S3_only"):
        by = O[mode].get("BYSET_" + g)
        if not by:
            continue
        for k, v in by.items():
            print("%-12s %-12s pop %4d fires %3d resc %2d brk %2d net %+.2f jit %+.2f/p95 %+.2f fit %+.2f test %+.2f" % (
                g, k, v["pop"], v["fires"], v["resc"], v["brk"], v["net"], v["jit_mean"], v["jit_p95"],
                v["halves"]["fit"]["net"], v["halves"]["test"]["net"]))
