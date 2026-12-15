"""Predictor accuracy on windows that actually have a monomer spectrum; and the 5-slot fate of
the 5 correct top-1 formulas."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
b["usable"] = b.formula_scores.apply(lambda d: any(v > -0.5 for v in d.values()))
fr = pd.to_numeric(b.f_rank_adj, errors="coerce")
for flag, g in b.groupby("usable"):
    f = pd.to_numeric(g.f_rank_adj, errors="coerce")
    print(f"usable={flag}: n={len(g)} top1={(f<=1).mean():.3f} top3={(f<=3).mean():.3f} median={f.median():.0f}")
print("\nno-monomer windows:", sorted(b.loc[~b.usable, "key"].tolist()))

print("\nthe 5 top-1 correct windows and their slot fate (5-slot merge: tier r<=5 -> slot 2r):")
ok = b[fr == 1]
print(ok[["key", "n_keys", "n_truth_keys", "rank_model_truthformula", "rank_model_top1"]].to_string(index=False))
print("of these, tier rank <=5:", int((pd.to_numeric(ok.rank_model_truthformula, errors="coerce") <= 5).sum()))

print("\nexplanation-score saturation per window:")
best = [max([v for v in r.formula_scores.values() if v > -0.5], default=np.nan) for r in b.itertuples(index=False)]
print("  best score p10/p50/p90:", np.nanpercentile(best, [10, 50, 90]).round(3))
gap = []
for r in b.itertuples(index=False):
    fs = r.formula_scores
    vals = [v for v in fs.values() if v > -0.5]
    if vals and fs.get(r.truth_formula, -9) > -0.5:
        gap.append(max(vals) - fs[r.truth_formula])
print("  best-minus-truth gap p10/p50/p90:", np.percentile(gap, [10, 50, 90]).round(3))
