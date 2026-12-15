"""Oracle ceiling of a compound-class prior on hardbench (leak-free w.r.t. the classifier).

Three variants per molecule:
  base        : candidates ordered by a baseline score, truth rank -> MRR@25 / top1
  filter      : keep only candidates whose class == truth class (oracle posterior, lambda=inf)
  soft_global : score += lam * log P_train(class(cand))   (no spectrum information)
Reported for clean baselines (frag_def, pop) and leak-inflated ones (rr8, nn) for reference.
"""
import numpy as np
import pandas as pd

CLS = pd.read_parquet("analysis/deepseek/work/cp_hardbench_cls.parquet")
bh = pd.read_parquet("work/hardbench/bench_hard.parquet",
                     columns=["mid", "pid", "smiles", "is_truth", "frag_def", "frag_base",
                              "pop", "rr8", "nn", "nn_ctrl", "eng", "mass"])
bh = bh.merge(CLS[["mid", "smiles", "cls"]], on=["mid", "smiles"], how="left", validate="many_to_one")

# train class prior (global) from hardbench candidates themselves as a stand-in;
# recomputed later from train.parquet outside the bench groups.
prior = CLS.cls.value_counts(normalize=True)
print("global class prior")
print(prior.round(4).to_string())

BASES = ["frag_def", "pop", "frag_base", "rr8", "nn", "nn_ctrl", "eng"]


def mrr_at(rank, k=25):
    return 0.0 if (rank is None or rank > k) else 1.0 / rank


def run(base, mode, lam=0.0):
    ranks, ranks_f, r1_fix, r1_break, n_kept = [], [], 0, 0, []
    for mid, g in bh.groupby("mid", sort=False):
        t = g[g.is_truth == 1]
        if len(t) != 1 or g[base].isna().all():
            continue
        t = t.iloc[0]
        s = g[base].fillna(-1e9).to_numpy(dtype=float)
        if mode == "soft_global":
            s = s + lam * np.log(g.cls.map(prior).fillna(1e-6).to_numpy(dtype=float))
        order = np.argsort(-s, kind="stable")
        pos = np.where(g.is_truth.to_numpy()[order] == 1)[0]
        if len(pos) == 0:
            continue
        r = int(pos[0]) + 1
        ranks.append(r)
        if mode == "filter":
            keep = (g.cls.to_numpy() == t.cls)
            k2 = order[keep[order]]
            n_kept.append(len(k2))
            p2 = np.where(g.is_truth.to_numpy()[k2] == 1)[0]
            r2 = int(p2[0]) + 1 if len(p2) else None
            ranks_f.append(r2)
            if r == 1 and r2 != 1:
                r1_break += 1
            if r != 1 and r2 == 1:
                r1_fix += 1
    out = dict(base=base, mode=mode, lam=lam, n=len(ranks),
               mrr=float(np.mean([mrr_at(r) for r in ranks])),
               top1=float(np.mean([r == 1 for r in ranks])),
               top25=float(np.mean([r <= 25 for r in ranks])))
    if mode == "filter":
        out.update(mrr_f=float(np.mean([mrr_at(r) for r in ranks_f])),
                   top1_f=float(np.mean([r == 1 for r in ranks_f])),
                   top25_f=float(np.mean([r is not None and r <= 25 for r in ranks_f])),
                   fix=r1_fix, brk=r1_break, kept=float(np.mean(n_kept)))
    return out


rows = []
for b in BASES:
    rows.append(run(b, "base"))
    rows.append(run(b, "filter"))
    for lam in [0.05, 0.1, 0.2, 0.4]:
        rows.append(run(b, "soft_global", lam))
d = pd.DataFrame(rows)
print(d.round(4).to_string(index=False))
d.to_csv("analysis/deepseek/work/cp_oracle.csv", index=False)
