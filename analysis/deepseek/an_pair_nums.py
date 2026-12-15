"""AN-PAIR: strict-pool counts and the LightGBM predict cost."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
import sys

sys.path.insert(0, str(HERE))
import an_pair_feats as pf  # noqa: E402
import lightgbm as lgb  # noqa: E402

meta = json.loads((WORK / "an_pair_train.json").read_text(encoding="utf-8"))
best = int(meta["best_iter"])
model = lgb.Booster(model_file=str(WORK / "an_pair_model.txt"))

for tag, name in (("warm", "an_pair_pool_warm.parquet"), ("cold", "an_pair_pool_cold.parquet")):
    df = pd.read_parquet(WORK / name)
    X = df[list(pf.FEATS)].to_numpy(np.float32)
    # warm up
    model.predict(X[:512], num_iteration=best)
    t0 = time.time()
    for _ in range(5):
        model.predict(X, num_iteration=best)
    dt = (time.time() - t0) / 5
    st = df[df.strict]
    print(f"{tag}: rows {len(df)} queries {df.key.nunique()} | strict rows {len(st)} "
          f"queries {st.key.nunique()} median {st.groupby('key').size().median():.1f} | "
          f"predict {1000 * dt:.1f} ms for {len(df)} rows = {1000 * dt / len(df):.4f} ms/pair")

print("model bytes", (WORK / "an_pair_model.txt").stat().st_size,
      "b64", int((WORK / "an_pair_model.txt").stat().st_size * 4 / 3))
