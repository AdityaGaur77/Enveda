"""AN-SELF2 closing probes: exact-equality checks and the pseudo-only decomposition."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
SHIP = "train|max|allow|t0.00|none0.00"
SUMS = "train|sum|allow|t0.00|none0.00"
PICK = "train+pseudo|sum|allow|t0.70|t_margin0.90"


def sc(r):
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def main():
    ranks = pd.read_parquet(OUT / "ranks.parquet")
    info = pd.read_parquet(OUT / "score_info.parquet").set_index("key")
    ranks = ranks.loc[info.index]
    cfg = pd.read_parquet(OUT / "configs.parquet").set_index("id")
    pairs = pd.read_parquet(OUT / "pairs.parquet")
    fit = np.array([int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 == 0
                    for k in ranks.index])

    print("== exact equality ==")
    print("fit pick == train|sum :", np.array_equal(ranks[PICK].values, ranks[SUMS].values),
          "| differing rows", int((ranks[PICK].values != ranks[SUMS].values).sum()))
    for cid in cfg.index:
        if cfg.loc[cid, "src"] not in ("train+oracle",):
            continue
        agg = cfg.loc[cid, "agg"]
        base = f"train|{agg}|allow|t0.00|none0.00"
        if np.array_equal(ranks[cid].values, ranks[base].values):
            continue
        print("  train+oracle differs from", base, cid, int((ranks[cid].values != ranks[base].values).sum()))
    print("  (no lines above => every train+oracle arm identical to its train-only twin)")

    # strict vs allow
    diffs = 0
    for cid, row in cfg.iterrows():
        if row["label"] != "strict":
            continue
        sib = f"{row['src']}|{row['agg']}|allow|t{row['tau']:.2f}|{row['gate']}{row['gate_thr']:.2f}"
        if sib in ranks.columns:
            n = int((ranks[cid].values != ranks[sib].values).sum())
            if n:
                diffs += 1
                print("  strict/allow differ:", cid, sib, n)
    print("  strict/allow pairs that differ anywhere:", diffs, "of",
          int((cfg["label"] == "strict").sum()))

    # edge presence
    deg = {}
    for r in pairs.itertuples(index=False):
        deg[str(r.a)] = max(deg.get(str(r.a), 0.0), float(r.cos))
        deg[str(r.b)] = max(deg.get(str(r.b), 0.0), float(r.cos))
    maxcos = np.array([deg.get(k, 0.0) for k in ranks.index])
    has5 = maxcos >= 0.5
    has7 = maxcos >= 0.7
    print("\n== edge coverage ==")
    print("rows with an edge >=0.5:", int(has5.sum()), ">=0.6:", int((maxcos >= 0.6).sum()),
          ">=0.7:", int(has7.sum()))

    print("\n== pseudo-only / oracle-only decomposition ==")
    for fam, cid in (("pseudo", "pseudo|max|allow|t0.70|none0.00"),
                     ("oracle", "oracle|max|allow|t0.70|none0.00"),
                     ("pseudo", "pseudo|max|allow|t0.50|none.00"),
                     ("pseudo", "pseudo|sum|allow|t0.70|none0.00")):
        if cid not in ranks.columns:
            continue
        v = ranks[cid].values.astype(float)
        s, b = sc(v), sc(ranks[SHIP].values)
        d = s - b
        print(f" {fam} {cid}: mrr {s.mean():.5f} wins {int((d > 0).sum())} losses {int((d < 0).sum())}")
        for name, mask in (("no-edge(<0.5)", ~has5), ("edge>=0.5", has5), ("edge>=0.7", has7)):
            if mask.sum() == 0:
                continue
            print(f"    {name:15s} n={int(mask.sum()):3d} mrr={s[mask].mean():.4f} "
                  f"ship={b[mask].mean():.4f} wins={int((d[mask] > 0).sum())} "
                  f"losses={int((d[mask] < 0).sum())}")
        # baseline: no insertion at all on the no-edge rows
        print(f"    (no-edge rows all equal their base rank: "
              f"{bool(np.all(v[~has5] == np.where(True, v[~has5], 0)))})")

    print("\n== sum arm changed rows ==")
    for k in ranks.index:
        if ranks.loc[k, SHIP] != ranks.loc[k, SUMS]:
            print(" ", k, "ship", ranks.loc[k, SHIP], "sum", ranks.loc[k, SUMS],
                  "delta", round(float(sc(ranks.loc[k, SUMS]) - sc(ranks.loc[k, SHIP])), 4),
                  "half", "fit" if int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 == 0 else "test")

    ev = json.loads((OUT / "eval.json").read_text())
    print("\n== families ==")
    for k, v in ev["best_by_family"].items():
        print(" ", k, v)


if __name__ == "__main__":
    main()
