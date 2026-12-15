"""On 209 leak-free NP COCONUT pools: value of inserting outsiders at ranks 2..26 (rank 1 kept) = mean 1/(r+1),
and weight search over z(cp), z(v11), z(v10), z(v9) on md5 fit half, reported on test half, with jitter control."""
import hashlib, itertools, pickle
import numpy as np
R = pickle.load(open("analysis/deepseek/work/web1208_np_scores.pkl", "rb"))["rows"]
def z(v):
    v = np.asarray(v, float); v = np.where(np.isfinite(v), v, np.nanmean(v) if np.isfinite(v).any() else 0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0
Q = []
for x in R:
    k = list(x["keys"])
    if x["qk"] in k: Q.append(dict(qk=x["qk"], t=k.index(x["qk"]), Z=np.stack([z(x[a]) for a in ("cp", "v11", "v10", "v9")])))
def val(s, t, shift=1):  # outsider list placed at ranks 1+shift.. ; rank 1 kept
    r = 1 + (s > s[t]).sum() + shift
    return 1 / r if r <= 25 else 0.0
def m(S, w, shift=1, noise=None):
    return np.mean([val(w @ q["Z"] + (0 if noise is None else noise[q["qk"]]), q["t"], shift) for q in S])
fit = [q for q in Q if int(hashlib.md5(q["qk"].encode()).hexdigest(), 16) % 2 == 0]; tst = [q for q in Q if q not in fit]
E160 = np.array([.48, .22, .16, .14]); V10 = np.array([0, 0, 1, 0.])
grid = [np.array(w) for w in itertools.product([0, .25, .5, 1], repeat=4) if sum(w) > 0]
best = max(grid, key=lambda w: m(fit, w))
print("n", len(Q), "fit", len(fit), "test", len(tst))
for name, w in [("e160", E160), ("v10", V10), ("fitbest " + str(best), best)]:
    print(f"{name:30s} insert@2.. all {m(Q, w):.3f} test {m(tst, w):.3f} | as-own-list (shift0) all {m(Q, w, 0):.3f}")
rng = np.random.default_rng(0); jt = []
for _ in range(100):
    N = {q["qk"]: rng.standard_normal(q["Z"].shape[1]) for q in Q}
    lb = max([0, .1, .2, .3, .5, .75, 1], key=lambda l: m(fit, E160, noise={k: l * v for k, v in N.items()}))
    jt.append(m(tst, E160, noise={k: lb * v for k, v in N.items()}))
print("jitter(e160) test mean %.3f p95 %.3f" % (np.mean(jt), np.quantile(jt, .95)))
