"""Rank of the truth inside its full COCONUT same-formula pool, per scorer and fused, vs random. Usage: coco_eval.py <scores.pkl>"""
import sys, pickle
import numpy as np, pandas as pd

def z(v):
    v = np.asarray(v, float); v = np.where(np.isfinite(v), v, np.nanmean(v) if np.isfinite(v).any() else 0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

R = pickle.load(open(sys.argv[1], "rb"))["rows"]
arms = {"cp": lambda x: z(x["cp"]), "v11": lambda x: z(x["v11"]), "v10": lambda x: z(x["v10"]), "san": lambda x: z(x["san"]),
        "cp+v11": lambda x: z(x["cp"]) + z(x["v11"]),
        "e160w": lambda x: 0.48 * z(x["cp"]) + 0.22 * z(x["v11"]) + 0.16 * z(x["v10"]) + 0.14 * z(x["v9"])}
rng = np.random.default_rng(0); out = {a: [] for a in arms}; out["random"] = []; n = []
for x in R:
    k = np.array(x["keys"])
    if x["qk"] not in k: continue
    t = int(np.where(k == x["qk"])[0][0]); n.append(len(k))
    for a, f in arms.items():
        s = f(x); out[a].append(1 + (s > s[t]).sum() + 0.5 * ((s == s[t]).sum() - 1))
    out["random"].append((len(k) + 1) / 2)
n = np.array(n)
print("queries", len(n), "pool median", np.median(n), "mean", n.mean().round(1), "pools>25:", (n > 25).mean().round(2))
for a, r in out.items():
    r = np.array(r); rr = np.where(r <= 25, 1 / r, 0)
    big = n > 25
    print(f"{a:7s} top1 {np.mean(r <= 1):.3f} top3 {np.mean(r <= 3):.3f} top25 {np.mean(r <= 25):.3f} MRR {rr.mean():.3f} | pools>25: top1 {np.mean(r[big] <= 1):.3f} top3 {np.mean(r[big] <= 3):.3f} top25 {np.mean(r[big] <= 25):.3f}")
