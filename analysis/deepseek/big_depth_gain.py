from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
df = pd.DataFrame(json.loads((ROOT / "analysis/deepseek/work/big_depth_bench.json").read_text())["rows"])
q = 796 / 897
for col in ["rank_pop", "rank_model", "rank_blend"]:
    r = df[col].astype(float)
    print(col)
    for cap in [25, 60, 200]:
        hit = r <= cap
        mrr = (1 / r.where(hit)).fillna(0).mean()
        cond = (1 / r.where(hit)).sum() / max(1, hit.sum())
        print(f"  mrr@{cap}", round(mrr, 6), f"gain={0.4*q*mrr:.5f}", "conditional", round(cond, 4), "hits", int(hit.sum()))
    # If only top-60 recovered and reranker puts them at their observed direct rank, same mrr60.
