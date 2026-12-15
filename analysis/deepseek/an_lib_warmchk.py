import json

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/anlib"
A = {r["key"]: r for r in json.load(open(f"{W}/score_warm_train_ext.json"))["rows"]}
# warm_train json was not saved (path bug); compare against the logged summary values instead
print("warm+ext per-molecule rank_amax distribution")
import collections

c = collections.Counter(A[k].get("rank_amax") for k in A)
print("rank<=5 molecules:", sum(v for k, v in c.items() if k is not None and k <= 5),
      "| null:", c.get(None, 0))
mrr5 = sum(0.0 if A[k].get("rank_amax") is None else (1 / (2 * A[k]["rank_amax"]) if A[k]["rank_amax"] <= 5 else 0.0)
           for k in A) / len(A)
print("recomputed mrr5", mrr5, "gain", 0.4 * (796 / 897) * mrr5)
