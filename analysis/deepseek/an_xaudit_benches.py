"""AN-XAUDIT step 2: inventory every bench that carries engine-1 (v_rank) ranks, and its leak status.

Checked:
  work/out_v66-sim{0,1,2}   the an_xmodel bench        (truths = train structures -> engine-1 saw them)
  work/out_v69-fair{0,1,2}  the fair sims              (np-free models: FPNet A + newranker_npfree)
  work/out_v65-sim*         the leaky first sims
  work/out_v62-sim*         the first sim attempt
  work/hardbench/           sanpier-holdout hard bench (per-scorer capture; engine-1?)
Run: py -3.14 -X utf8 analysis/deepseek/an_xaudit_benches.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

def peek_rank_rows(p):
    rk = pd.read_parquet(p)
    cols = list(rk.columns)
    n_mid = rk.mid.nunique() if "mid" in cols else "?"
    has_v = "v_rank" in cols
    truth = None
    if has_v and "is_truth" in cols:
        t = rk[rk.v_rank == 1].groupby("mid").is_truth.max()
        truth = round(float(t.mean()), 4)
    return dict(path=str(p), rows=len(rk), mids=n_mid, cols=cols, v_rank=has_v, v_top1=truth)

out = {}
for d in sorted(ROOT.glob("work/out_v6*")):
    p = d / "rank_rows.parquet"
    if p.exists():
        try:
            out[d.name] = peek_rank_rows(p)
        except Exception as e:
            out[d.name] = {"path": str(p), "error": repr(e)}
for name in ("hardbench", "isobench"):
    d = ROOT / "work" / name
    if d.exists():
        for p in sorted(d.glob("*.parquet")):
            try:
                df = pd.read_parquet(p)
                out[f"{name}/{p.name}"] = dict(rows=len(df), cols=list(df.columns)[:40])
            except Exception as e:
                out[f"{name}/{p.name}"] = {"error": repr(e)}

print(json.dumps(out, indent=1, default=str))
(ROOT / "analysis/deepseek/work/an_xaudit_benches.json").write_text(
    json.dumps(out, indent=1, default=str), encoding="utf-8")
