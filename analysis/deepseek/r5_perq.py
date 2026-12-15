import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f in ("r5_analysis_300_deepall.json", "r5_analysis_300_all.json",
          "r5_analysis_100_all100.json", "r5_analysis_1000_1000.json"):
    A = json.load(open(W + f))
    pq = A["per_q"]
    n = len(pq)
    present = sum(1 for r in pq if r.get("rank") is not None and r.get("rank") > 0 or (r.get("in_pool") if "in_pool" in r else False))
    print(f, "n_per_q", n, "keys", list(pq[0].keys()))
    print("   first", {k: pq[0][k] for k in list(pq[0].keys())[:12]})
    ranks = [r.get("rank") for r in pq]
    print("   ranks none", sum(1 for r in ranks if r is None), "ranks>0", sum(1 for r in ranks if r))
