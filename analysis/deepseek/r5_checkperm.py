import json, numpy as np
A = json.load(open(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r5_analysis_100.json"))
q = A["per_q"]
pres = [x for x in q if x["truth_in"]]
exp = np.mean([min(25, x["n"]) / x["n"] for x in pres])
print("conditional analytic top25 %.3f ; unconditional %.3f" % (exp, exp * len(pres) / len(q)))
print("presence", len(pres), len(q), "n quantiles", np.percentile([x["n"] for x in pres], [10, 50, 90]))
print("n quantiles all", np.percentile([x["n"] for x in q], [10, 50, 90]))
