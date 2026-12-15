"""Evaluate blind-prior subtraction: s' = z(s) - a*z(prior), prior = mean score of each candidate vs decoy isomer spectra.
md5 fit/test split, a chosen on fit, fit-selected random-jitter control."""
import hashlib, pickle
import numpy as np, pandas as pd
W = "analysis/deepseek/work/"

def z(v):
    v = np.asarray(v, float); v = np.where(np.isfinite(v), v, np.nanmean(v)); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

main = {x["qk"]: x for x in pickle.load(open(W + "web1208_np_scores.pkl", "rb"))["rows"]}
pri = {}
for r in pd.read_pickle(W + "web1208_np_prior.pkl"):
    qk = r["qk"].split("#")[0]; pri.setdefault(qk, []).append(r)
Q = []
for qk, x in main.items():
    if qk not in pri or qk not in x["keys"]: continue
    keys = list(x["keys"]); t = keys.index(qk)
    d = {}
    for arm in ("cp", "v11"):
        P = []
        for r in pri[qk]:
            m = dict(zip(r["keys"], r[arm])); P.append(z([m.get(k, np.nan) for k in keys]))
        d[arm] = (z(x[arm]), np.mean(P, 0))
    Q.append(dict(qk=qk, t=t, d=d, n=len(keys)))

def rr(s, t):
    r = 1 + (s > s[t]).sum() + 0.5 * ((s == s[t]).sum() - 1); return 1 / r if r <= 25 else 0.0

def score(q, a, arm):
    if arm == "cp+v11":
        return sum(q["d"][k][0] - a * q["d"][k][1] for k in ("cp", "v11"))
    s, p = q["d"][arm]; return s - a * p

fit = [q for q in Q if int(hashlib.md5(q["qk"].encode()).hexdigest(), 16) % 2 == 0]; tst = [q for q in Q if q not in fit]
G = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
print("queries", len(Q), "fit", len(fit), "test", len(tst), "pool median", np.median([q["n"] for q in Q]))
for arm in ("cp", "v11", "cp+v11"):
    m = lambda S, a: np.mean([rr(score(q, a, arm), q["t"]) for q in S])
    res = {a: (m(fit, a), m(tst, a), m(Q, a)) for a in G}
    b = max(G, key=lambda a: res[a][0])
    print(arm, " ".join(f"a{a}:{res[a][2]:.3f}" for a in G), "| best-fit a", b, "test %.3f vs a0 %.3f" % (res[b][1], res[0][1]))
    rng = np.random.default_rng(1); jt = []
    for _ in range(200):
        N = {q["qk"]: rng.standard_normal(q["n"]) for q in Q}
        js = lambda S, a: np.mean([rr(score(q, 0, arm) + a * N[q["qk"]], q["t"]) for q in S])
        jb = max(G, key=lambda a: js(fit, a)); jt.append(js(tst, jb))
    print("   jitter test mean %.3f p95 %.3f" % (np.mean(jt), np.quantile(jt, .95)))
