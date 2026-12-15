import pandas as pd, numpy as np

# 1. Load v69-fair0..2 rank_rows + eng1_rows
rfs = [pd.read_parquet(f"work/out_v69-fair{s}/rank_rows.parquet") for s in [0,1,2]]
efs = [pd.read_parquet(f"work/out_v69-fair{s}/eng1_rows.parquet") for s in [0,1,2]]
rf = pd.concat(rfs, ignore_index=True)
ef = pd.concat(efs, ignore_index=True)

print("rf shape:", rf.shape, "ef shape:", ef.shape)
# Join rf with ef on (mid, key, shard) - left join so no rf rows lost!
m = rf.merge(ef, on=["mid", "key", "shard"], how="left", suffixes=("", "_ef"))
print("merged shape:", m.shape)

def eval_mrr(df, score_col=None, rank_col="final_rank"):
    if score_col is not None:
        df = df.sort_values(["mid", score_col], ascending=[True, False]).copy()
        df["_r"] = df.groupby("mid").cumcount() + 1
    else:
        df = df.copy()
        df["_r"] = df[rank_col]
    tr = df[df.is_truth == 1]
    r = tr["_r"].values
    mrr = np.where(r <= 25, 1.0 / r, 0.0).mean()
    top1 = (r == 1).mean()
    return mrr, top1

base_mrr, base_t1 = eval_mrr(m)
print(f"Baseline v69-fair (n={m.mid.nunique()}): MRR@25={base_mrr:.4f}, Top1={base_t1:.4f}")

# Check where rank 1 vs rank 2 disagree across: final_rank, v_rank, gl, fn_score, pol_pos vs pol_neg
r1 = m[m.final_rank == 1].set_index("mid")
r2 = m[m.final_rank == 2].set_index("mid")
pairs = r1.join(r2, lsuffix="_1", rsuffix="_2")
print("\nRank 1 vs Rank 2 pairs:", len(pairs))
print("  r1 is truth:", pairs.is_truth_1.sum(), "r2 is truth:", pairs.is_truth_2.sum())

# Check pos vs neg agreement when both exist!
both_pol = pairs[pairs.f_model_views__pol_pos_gap_1.notna() & pairs.f_model_views__pol_neg_gap_1.notna()]
print("  pairs with both pol_pos & pol_neg:", len(both_pol))

# Check GLACIER + v_rank + fragnet agreement when r2 beats r1!
cond_gl = (pairs.gl_2 - pairs.gl_1) > 0.05
cond_vr = pairs.v_rank_2 < pairs.v_rank_1
cond_fn = pairs.f_fragnet__fn_score_2 > pairs.f_fragnet__fn_score_1
for name, c in [("gl_2 - gl_1 > 0.05", cond_gl),
                ("gl_2 - gl_1 > 0.10", (pairs.gl_2 - pairs.gl_1) > 0.10),
                ("gl_2 > gl_1 & vr2 < vr1", (pairs.gl_2 > pairs.gl_1) & cond_vr),
                ("gl_2 > gl_1 & fn2 > fn1", (pairs.gl_2 > pairs.gl_1) & cond_fn),
                ("gl_2 - gl_1 > 0.05 & vr2 < vr1 & fn2 > fn1", cond_gl & cond_vr & cond_fn)]:
    sub = pairs[c]
    w = int(sub.is_truth_2.sum())
    l = int(sub.is_truth_1.sum())
    print(f"  [{name:42s}] fired={len(sub):3d}, r2=truth(W)={w:2d}, r1=truth(L)={l:2d}, dMRR={(w-l)*0.5/len(pairs):+.4f}")

# Check per-shard breakdown for best gate
g = cond_gl & cond_vr
for s in [0, 1, 2]:
    sub = pairs[(pairs.shard_1 == s) & g]
    n_s = (pairs.shard_1 == s).sum()
    w, l = int(sub.is_truth_2.sum()), int(sub.is_truth_1.sum())
    print(f"    shard {s}: fired={len(sub)}, W={w}, L={l}, dMRR={(w-l)*0.5/n_s:+.4f}")
