"""Extra AN-COLD checks: paired bootstrap, exogenous-only subset, library composition."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
ARM = "rank_m5_amean"
Q = 796 / 897


def m(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


def load(name):
    df = pd.DataFrame(json.loads((W / name).read_text())["rows"]).set_index("key")
    df["delta"] = m(df[ARM]) - m(df.rank_model)
    df["cos1"] = np.where(df.truth_top1_modcos > 0, df.truth_top1_modcos ** 0.25, 0.0)
    return df


def boot_delta(df, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    da = m(df[ARM])
    db = m(df.rank_model)
    n = len(df)
    idx = rng.integers(0, n, (n_boot, n))
    d = (da[idx] - db[idx]).mean(1)
    return dict(mean=float((da - db).mean()), lo95=float(np.quantile(d, 0.025)),
                hi95=float(np.quantile(d, 0.975)), p_le0=float((d <= 0).mean()))


print("paired bootstrap, arm", ARM, "vs rank_model (5-slot mrr delta, 4000 draws)")
for name, path in (("warm", "analog_deployed_w4.json"), ("cold", "an_cold_enveda.json"),
                   ("cold2", "an_cold2.json")):
    df = load(path)
    b = boot_delta(df)
    print(f"  {name:6s} mean {b['mean']:+.5f} 95% [{b['lo95']:+.5f},{b['hi95']:+.5f}] p<=0 {b['p_le0']:.3f}"
          f"   gain_conv(arm mrr5) {0.4 * Q * m(df[ARM]).mean():+.5f}")

# ---- exogenous-only subset: queries whose anchors are molecules absent from enveda-180
tr = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14", "instrument_type"]).to_pandas()
tr["inchikey14"] = tr.inchikey14.astype(str)
en = set(tr.loc[tr.ingest_lib == "enveda-180", "inchikey14"].unique())
print("\ncold library composition (train minus enveda-180):")
print(tr[tr.ingest_lib != "enveda-180"].instrument_type.value_counts(dropna=False).head(8).to_string())
print("total non-enveda rows", int((tr.ingest_lib != "enveda-180").sum()),
      "of which timsTOF", int(((tr.ingest_lib != "enveda-180") & (tr.instrument_type == "timsTOF")).sum()))

for name, nbname in (("cold", "an_cold_enveda_neighbors.parquet"), ("cold2", "an_cold2_neighbors.parquet")):
    nb = pd.read_parquet(W / nbname)
    nb["anchor_in_enveda"] = nb.libkey.astype(str).isin(en)
    share = nb.groupby("key").anchor_in_enveda.mean()
    df = load("an_cold_enveda.json" if name == "cold" else "an_cold2.json")
    df["env_share"] = share.reindex(df.index).fillna(0.0)
    pure = df[(df.env_share == 0) & (df.n_analog > 0)]
    mixed = df[(df.env_share > 0)]
    print(f"\n{name}: pure-exogenous queries {len(pure)} total {pure.delta.sum():+.4f} mean {pure.delta.mean():+.4f} "
          f"harm {int((pure.delta < 0).sum())} | mixed {len(mixed)} total {mixed.delta.sum():+.4f} "
          f"mean {mixed.delta.mean():+.4f} harm {int((mixed.delta < 0).sum())}")
    print(f"   boot pure-exogenous: {boot_delta(pure) if len(pure) > 5 else 'n/a'}")
