"""AN-PAIR pool diagnostics: how independent is the predicted Tanimoto from modified cosine?"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE))
import an_pair_feats as pf  # noqa: E402

meta = json.loads((WORK / "an_pair_train.json").read_text(encoding="utf-8"))
best = int(meta["best_iter"])

import lightgbm as lgb  # noqa: E402

model = lgb.Booster(model_file=str(WORK / "an_pair_model.txt"))

for tag, name in (("warm", "an_pair_pool_warm.parquet"), ("cold", "an_pair_pool_cold.parquet")):
    df = pd.read_parquet(WORK / name)
    df["pred"] = model.predict(df[list(pf.FEATS)].to_numpy(np.float32), num_iteration=best)
    rhos, in_strict, top_gap = [], [], []
    for key, g in df.groupby("key"):
        if len(g) < 6:
            continue
        r = pd.Series(g.pred).rank()
        c = pd.Series(g.modcos).rank()
        rhos.append(float(np.corrcoef(r, c)[0, 1]))
        top = g.sort_values("pred", ascending=False).head(5)
        in_strict.append(float(top.strict.mean()))
        top_gap.append(float(top.modcos.mean() - g.modcos.sort_values(ascending=False).head(5).mean()))
    print(f"{tag}: queries {len(df.key.unique())}, rows {len(df)}, "
          f"median spearman(pred, modcos) {np.median(rhos):.3f}, "
          f"share of pred-top5 in strict pool {np.mean(in_strict):.3f}, "
          f"mean d(modcos of five) {np.mean(top_gap):+.3f}")
