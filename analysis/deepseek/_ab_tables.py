import json, pandas as pd, numpy as np

F = {
    "A base": "extprec_ab_rows_A_base.csv", "A floor": "extprec_ab_rows_A_floor.csv",
    "B base": "extprec_ab_rows_B_base.csv", "B floor": "extprec_ab_rows_B_floor.csv",
    "A+B base": "extprec_ab_rows_ApB_base.csv", "A+B floor": "extprec_ab_rows_ApB_floor.csv",
    "C base (extlib2)": "extprec_rows_base.csv", "C floor (extlib2)": "extprec_rows_floor.csv",
}
BANDS = [(0.90, 1.01, "[0.90,1]"), (0.88, 0.90, "[0.88,0.90)"), (0.80, 0.88, "[0.80,0.88)"),
         (0.80, 0.90, "[0.80,0.90)"), (0.78, 0.80, "[0.78,0.80)"), (0.75, 0.78, "[0.75,0.78)"),
         (0.72, 0.75, "[0.72,0.75)"), (0.72, 0.80, "[0.72,0.80)"), (0.65, 0.72, "[0.65,0.72)")]
out = {}
for name, f in F.items():
    d = pd.read_csv("analysis/deepseek/" + f)
    hp = d[d.mass_pass.fillna(False).astype(bool)].copy()
    rec = dict(n_mol=len(d), n_hit=len(hp), n_correct=int(hp.correct.sum()),
               truth_in_lib=float(d.truth_in_lib.mean()) if "truth_in_lib" in d else None,
               n_val=int(d.val_split.sum()), val_n_hit=int(hp.val_split.sum()),
               val_n_correct=int(hp[hp.val_split].correct.sum()),
               max_cos=round(float(hp.best_cos.max()), 3) if len(hp) else None, bands={})
    for lo, hi, lab in BANDS:
        b = hp[(hp.best_cos >= lo) & (hp.best_cos < hi)]
        bv = b[b.val_split]
        rec["bands"][lab] = dict(n=len(b), correct=int(b.correct.sum()),
                                 prec=round(float(b.correct.mean()), 3) if len(b) else None,
                                 val_n=len(bv), val_correct=int(bv.correct.sum()))
    out[name] = rec
    print(name, "| mol", rec["n_mol"], "hits", rec["n_hit"], "corr", rec["n_correct"],
          "cov", rec["truth_in_lib"], "maxcos", rec["max_cos"],
          "val", rec["val_n_hit"], "/", rec["val_n_correct"])
    for lab, r in rec["bands"].items():
        if r["n"] or lab in ("[0.80,0.88)", "[0.72,0.80)"):
            print(f"    {lab:<12} n={r['n']:>4} corr={r['correct']:>3} prec={r['prec']} val={r['val_n']}/{r['val_correct']}")
json.dump(out, open("analysis/deepseek/extprec_ab_tables.json", "w"), indent=1)
