"""AN_GATE step 3: robustness + anatomy.

(1) Two more board-computable unused signals from the task's example list: cross-engine FORMULA agreement
    at rank 1 (engine-1's pick vs the fused top-1; GLACIER's best vs the fused top-1).
(2) Bootstrap CIs for the headline separation AUCs (test half, changed molecules).
(3) The FULL preregistered threshold grid evaluated on the test half (undo arm) -- shows the negative
    result is not one threshold's artifact.
(4) Anatomy of the 22 hurt molecules.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from an_gate_feats import build, rr
from an_gate_main import boot_ci, auc

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

df = build()

# ---- (1) cross-engine formula agreement at rank 1
rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v69-fair{k}/rank_rows.parquet") for k in (0, 1, 2)],
               ignore_index=True)
rk["mid"] = rk.mid.astype(str)
e1 = pd.concat([pd.read_parquet(ROOT / f"work/out_v69-fair{k}/eng1_rows.parquet") for k in (0, 1, 2)],
               ignore_index=True)
e1["mid"] = e1.mid.astype(str)
fa_v, fa_gl = [], []
for mid in df.mid:
    g = rk[rk.mid == mid]
    top1_form = g.sort_values("fused_rank").iloc[0].formula
    v1 = g[g.v_rank == 1]
    fa_v.append(int(len(v1) and str(v1.iloc[0].formula) == str(top1_form)))
    gl = g.dropna(subset=["gl"])
    fa_gl.append(int(len(gl) and gl.sort_values("gl", ascending=False).iloc[0].formula == top1_form))
df["form_agree_v"] = fa_v          # engine-1 rank-1 shares the fused top-1 formula
df["form_agree_gl"] = fa_gl        # GLACIER best shares the fused top-1 formula

df["pub_lib"] = df.lib_max < 0.825
df["pub_pos"] = df.positive_only
df["pub"] = df.pub_lib & df.pub_pos
fit, test = df[df.half == "fit"], df[df.half == "test"]
ch_fit, ch_test, ch_all = fit[fit.changed], test[test.changed], df[df.changed]
print(f"changed: fit {len(ch_fit)} (hurt {int(ch_fit.hurt.sum())}), test {len(ch_test)} (hurt {int(ch_test.hurt.sum())})")

print("\n(1) formula-agreement AUCs (hurt = class 1):")
for col in ("form_agree_v", "form_agree_gl"):
    print(f"  {col:14s} fit {auc(ch_fit[col], ch_fit.hurt):.3f}  test {auc(ch_test[col], ch_test.hurt):.3f}"
          f"  all {auc(ch_all[col], ch_all.hurt):.3f}  | prevalence fit {ch_fit[col].mean():.2f} test {ch_test[col].mean():.2f}")

print("\n(2) headline separation AUCs with 95% bootstrap CI (test half, changed molecules):")
rng = np.random.default_rng(0)
rows = []
for col, flip in (("mass_da", False), ("old_gap", True), ("fz_gap", False), ("pub_lib", False),
                  ("pub_pos", False), ("gl_gap", False), ("n_cand", False), ("top_form_n", False),
                  ("form_agree_v", False), ("form_agree_gl", False)):
    x = ch_test[col].values.astype(float)
    if flip:
        x = -x                                     # small gap -> hurt: flip so AUC > 0.5 means "separates"
    y = ch_test.hurt.values.astype(int)
    n = len(x)
    bs = []
    for _ in range(10000):
        i = rng.integers(0, n, n)
        bs.append(auc(x[i], y[i]))
    rows.append(dict(signal=col + (" (small->hurt)" if flip else ""), auc=round(float(auc(x, y)), 3),
                     lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3)))
ac = pd.DataFrame(rows)
print(ac.to_string(index=False))
ac.to_csv(W / "an_gate_auc_ci.csv", index=False)

# paired: mass vs the public reproducible gate, test half
rng = np.random.default_rng(0)
xm, xp, y = ch_test.mass_da.values, ch_test.pub.values.astype(float), ch_test.hurt.values.astype(int)
n = len(xm); ds = []
for _ in range(10000):
    i = rng.integers(0, n, n)
    ds.append(auc(xm[i], y[i]) - auc(xp[i], y[i]))
print(f"\npaired AUC diff mass_da - public_gate (test): {np.mean(ds):+.3f} "
      f"[{np.percentile(ds, 2.5):+.3f}, {np.percentile(ds, 97.5):+.3f}]")
xo = -ch_test.old_gap.values
ds = []
for _ in range(10000):
    i = rng.integers(0, n, n)
    ds.append(auc(xo[i], y[i]) - auc(xp[i], y[i]))
print(f"paired AUC diff small_old_gap - public_gate (test): {np.mean(ds):+.3f} "
      f"[{np.percentile(ds, 2.5):+.3f}, {np.percentile(ds, 97.5):+.3f}]")

# ---- (3) full preregistered grid on the TEST half (undo arm; delta = mean over the 127 test molecules)
print("\n(3) FULL grid, test half, undo arm (restore fused list inside the gate):")
is_test = df.half.values == "test"
rows = []
for col in ("fz_gap", "old_gap", "mass_da", "n_cand", "top_form_n"):
    qs = np.quantile(ch_fit[col].dropna(), [1 / 3, 1 / 2, 2 / 3])
    for t in qs:
        for d in ("le", "gt"):
            m = ((df[col] <= t) if d == "le" else (df[col] > t)).values
            arm = np.where(m & is_test, df.d_undo, 0.0)[is_test]   # mean over the 127 test molecules
            mean, lo, hi = boot_ci(arm)
            sub = df[m & is_test]                    # gate members inside the test half
            rows.append(dict(signal=col, thr=round(float(t), 3), dir=d, n_test=int(m[is_test].sum()),
                             helped=int(sub.helped.sum()), hurt=int(sub.hurt.sum()),
                             r1win=int(((sub.r_pre == 1) & (sub.r_post != 1)).sum()),
                             r1loss=int(((sub.r_pre != 1) & (sub.r_post == 1)).sum()),
                             delta=round(mean, 4), lo=round(lo, 4), hi=round(hi, 4)))
for col in ("has_mh", "is_tims", "form_agree_v", "form_agree_gl"):
    m = df[col].astype(bool).values
    arm = np.where(m & is_test, df.d_undo, 0.0)[is_test]
    mean, lo, hi = boot_ci(arm)
    sub = df[m & is_test]
    rows.append(dict(signal=col, thr="-", dir="=", n_test=int(sub.shape[0]),
                     helped=int(sub.helped.sum()), hurt=int(sub.hurt.sum()),
                     r1win=int(((sub.r_pre == 1) & (sub.r_post != 1)).sum()),
                     r1loss=int(((sub.r_pre != 1) & (sub.r_post == 1)).sum()),
                     delta=round(mean, 4), lo=round(lo, 4), hi=round(hi, 4)))
gr = pd.DataFrame(rows).sort_values("delta", ascending=False)
print(gr.to_string(index=False))
gr.to_csv(W / "an_gate_grid_test.csv", index=False)
print(f"\ngrid arms with delta > 0 on the test half: {int((gr.delta > 0).sum())} / {len(gr)}")

# ---- (4) anatomy of the 22 hurt molecules
print("\n(4) the 22 hurt molecules (full bench):")
hu = df[df.hurt].sort_values("d_undo", ascending=False)
print(hu[["mid", "r_pre", "r_post", "lib_max", "mass_da", "old_gap", "fz_gap", "gl_gap", "has_mh",
          "positive_only", "top_form_n", "d_undo"]].to_string(index=False))
print("\nsummary: pre rank 1:", int((hu.r_pre == 1).sum()), "| pre rank 2-3:", int(hu.r_pre.between(2, 3).sum()),
      "| lib_max>=0.825:", int((hu.lib_max >= 0.825).sum()), "| has_mh:", int(hu.has_mh.sum()),
      "| mass>=350:", int((hu.mass_da >= 350).sum()))
print("hurt mass median:", round(float(hu.mass_da.median()), 1), "vs helped mass median:",
      round(float(df[df.helped].mass_da.median()), 1))
hu.to_csv(W / "an_gate_hurt.csv", index=False)
print("\nsaved work/an_gate_hurt.csv, work/an_gate_auc_ci.csv, work/an_gate_grid_test.csv")
