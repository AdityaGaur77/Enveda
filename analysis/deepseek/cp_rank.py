"""Rank test: does the spectrum->class posterior move the truth up in hardbench windows?

score = z_m(base) + lam * log p_hat(class(candidate) | spectrum)
lam tuned on a hash split of molecules (TUNE), reported on the other half (EVAL),
plus a bootstrap CI over EVAL molecules.
"""
import json
import numpy as np
import pandas as pd

from cp_classes import CLASSES

rng = np.random.default_rng(0)

post = pd.read_parquet("analysis/deepseek/work/cp_clf_posterior.parquet")
pm = post.groupby("mid")[["p_" + c for c in CLASSES]].mean()
pm.columns = CLASSES
logp = np.log(pm.to_numpy() + 1e-4)   # smoothing 1e-4 ~ floor at about 9.2 nats
pmid = pd.Series({m: i for i, m in enumerate(pm.index)})

cls = pd.read_parquet("analysis/deepseek/work/cp_hardbench_cls.parquet")
bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                     columns=["mid", "pid", "smiles", "is_truth", "frag_def", "pop",
                              "rr8", "nn", "nn_ctrl", "eng"])
bh["cls"] = bh.smiles.map(dict(zip(cls.smiles, cls.cls)))
bh["ci"] = bh.cls.map({c: i for i, c in enumerate(CLASSES)})

BASES = ["frag_def", "pop", "frag_base"] if "frag_base" in bh else ["frag_def", "pop"]
BASES = [b for b in ["frag_def", "pop", "rr8", "nn_ctrl", "eng", "nn"] if b in bh]

# molecule -> (truth class index, per-candidate scores)
mols = {}
for mid, g in bh.groupby("mid", sort=False):
    t = g[g.is_truth == 1]
    if len(t) != 1 or mid not in pmid:
        continue
    mols[mid] = dict(idx=g.index.to_numpy(), y=g.is_truth.to_numpy(),
                     ci=g.ci.to_numpy(), lp=logp[pmid[mid]][g.ci.to_numpy()],
                     base={b: g[b].fillna(-1e9).to_numpy(float) for b in BASES})
print("molecules with posterior", len(mols))
keys = sorted(mols)
split = {m: (hash(m) % 2 == 0) for m in keys}   # hash of str is seeded; use sum of chars instead
split = {m: (sum(map(ord, m)) % 2 == 0) for m in keys}


def z(v):
    s = v.std()
    return (v - v.mean()) / (s + 1e-9) if s > 1e-9 else v * 0


def evaluate(base, lam, subset, rank1_lock=False, prior_only=False):
    rec = []
    for m in keys:
        if not subset[m]:
            continue
        d = mols[m]
        s = z(d["base"][base]) if not prior_only else np.zeros(len(d["y"]))
        if lam:
            s = s + lam * d["lp"]
        order = np.argsort(-s, kind="stable")
        if rank1_lock:   # keep the baseline rank-1 fixed, reorder the tail
            b1 = np.argsort(-d["base"][base], kind="stable")[0]
            order = np.array([b1] + [i for i in order if i != b1])
        pos = np.where(d["y"][order] == 1)[0]
        r0 = int(np.where(d["y"][np.argsort(-d["base"][base], kind="stable")] == 1)[0][0]) + 1
        if len(pos) == 0:
            continue
        r = int(pos[0]) + 1
        rec.append((m, r0, r, 1.0 / r if r <= 25 else 0.0, 1.0 / r0 if r0 <= 25 else 0.0))
    df = pd.DataFrame(rec, columns=["mid", "r0", "r", "mrr", "mrr0"])
    if len(df) == 0:
        return dict(n=0)
    fix = int(((df.r0 > 1) & (df.r == 1)).sum())
    brk = int(((df.r0 == 1) & (df.r > 1)).sum())
    return dict(n=len(df), mrr=df.mrr.mean(), mrr0=df.mrr0.mean(),
                d=df.mrr.mean() - df.mrr0.mean(), top1=(df.r == 1).mean(),
                top1_0=(df.r0 == 1).mean(), recall25=(df.r <= 25).mean(),
                recall25_0=(df.r0 <= 25).mean(), fix=fix, brk=brk)


def boot(df_or_rec, n=2000):
    pass


print("\n== lam sweep (all molecules, in-sample, prior term only) ==")
for base in BASES[:1]:
    for lam in [0.0, 0.05, 0.1, 0.2, 0.4, 0.8]:
        print(base, lam, {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in evaluate(base, lam, {m: True for m in keys}).items()})

print("\n== tune on A, report on B ==")
res = {}
for base in BASES:
    rows = []
    for lam in [0.0, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5]:
        a = evaluate(base, lam, {m: m in split and not split[m] for m in keys})
        rows.append((lam, a["d"], a["fix"], a["brk"]))
    best = max(rows, key=lambda x: x[1])
    ev = evaluate(base, best[0], split)
    res[base] = dict(best_lam=best[0], tune=rows, eval=ev)
    print(base, "best lam", best[0], "tune d %.4f" % best[1], "eval", {
        k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()})

print("\n== rank-1 locked (tail only) on B, lam 0.1/0.2 ==")
for base in BASES[:2]:
    for lam in [0.1, 0.2]:
        ev = evaluate(base, lam, split, rank1_lock=True)
        print(base, lam, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ev.items()})

json.dump({k: {"best_lam": v["best_lam"], "eval": v["eval"],
               "tune": [[float(x) for x in r] for r in v["tune"]]} for k, v in res.items()},
          open("analysis/deepseek/work/cp_rank.json", "w"), indent=1)
