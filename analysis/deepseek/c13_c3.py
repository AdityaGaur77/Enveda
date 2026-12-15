"""C13_C: price the V10-ratio guard (arm b fires only if V10(chal) >= T * V10(lead)) on the 24 r5 wcap arm-b fires
vs dropping the same number of random fires (2000 draws). Reads work/c13_c2.json + c13_c.json (halves)."""
import json
import numpy as np
W = __import__("pathlib").Path(__file__).resolve().parent / "work"
R = json.load(open(W / "c13_c2.json"))["armb_v10_ratio"]
H = {r["qk"]: r["h"] for r in json.load(open(W / "c13_c.json"))["null_rows"]}
rng = np.random.default_rng(1316)
for T in (1.5, 2.0, 3.0):
    drop = [r for r in R if r["v10_ratio"] < T]
    gain = -sum(r["delta"] for r in drop)
    null = np.array([-sum(R[i]["delta"] for i in rng.choice(len(R), len(drop), replace=False)) for _ in range(2000)])
    print(dict(T=T, kept=len(R) - len(drop), dropped=len(drop), fix_dropped=sum(r["delta"] > 0 for r in drop),
               hurt_dropped=sum(r["delta"] < 0 for r in drop), units=gain,
               fit=-sum(r["delta"] for r in drop if H[r["qk"]] == 0), test=-sum(r["delta"] for r in drop if H[r["qk"]] == 1),
               jit_mean=round(null.mean(), 3), jit_p95=float(np.quantile(null, .95)), p=round((np.sum(null >= gain - 1e-12) + 1) / 2001, 4),
               weak_kept=sum(r["weak"] and r["v10_ratio"] >= T for r in R), nonweak_kept=sum((not r["weak"]) and r["v10_ratio"] >= T for r in R)))
