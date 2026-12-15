import pickle
import numpy as np

d = pickle.load(open(r"analysis/deepseek/work/t12_subf_cov.pkl", "rb"))
print("lists", len(d))
for k in list(d)[:3]:
    v = d[k]
    print(k, "n_spec", v["n_spec"], "n", len(v["cov"]), np.round(v["cov"][:8], 3))
c = np.concatenate([np.asarray(v["cov"], float) for v in d.values()])
print("cells", c.size, "nan", int(np.isnan(c).sum()))
print("q", np.round(np.nanquantile(c, [0, .05, .1, .25, .5, .75, .9, .95, 1]), 3))
print("frac==1", float(np.nanmean(c >= 0.999)), "frac==0", float(np.nanmean(c <= 0.001)))
# per-list spread within top 5
sp = []
for v in d.values():
    a = np.asarray(v["cov"], float)[:5]
    if np.isfinite(a).all() and len(a) == 5:
        sp.append(a.max() - a.min())
print("lists with full top5", len(sp), "spread q", np.round(np.quantile(sp, [.1, .25, .5, .75, .9]), 3) if sp else None)
