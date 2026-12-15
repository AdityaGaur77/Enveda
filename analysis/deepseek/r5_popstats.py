import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f in ("r5_pop_stats.json", "r5_qstats.json", "r5_pool_stats2.json"):
    print("==", f)
    print(json.dumps(json.load(open(W + f)), indent=1)[:2500])
