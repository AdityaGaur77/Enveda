import json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f in ("r5_analysis_300_deepall.json", "r5_analysis_300_deep300.json", "r5_analysis_1000_1000.json", "r5_analysis_100_all100.json"):
    A = json.load(open(W + f))
    pq = A["per_q"]
    tin = sum(1 for r in pq if r["truth_in"])
    print(f, "n", len(pq), "truth_in", tin, "rank_fused<=25", sum(1 for r in pq if r["rank_fused"] and r["rank_fused"] <= 25),
          "median n", sorted(r["n"] for r in pq)[len(pq)//2])
