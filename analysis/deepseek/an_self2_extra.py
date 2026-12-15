"""AN-SELF2 extras: no-insert baseline, sum-vs-max decomposition, forced-pseudo pick, twin rows."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

SHIP = "train|max|allow|t0.00|none0.00"
SUMS = "train|sum|allow|t0.00|none0.00"


def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


def sc(r, k=25):
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= k), 1.0 / np.maximum(r, 1), 0.0)


def main():
    ranks = pd.read_parquet(OUT / "ranks.parquet")
    info = pd.read_parquet(OUT / "score_info.parquet").set_index("key")
    ranks = ranks.loc[info.index]
    cfg = pd.read_parquet(OUT / "configs.parquet").set_index("id")
    meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    fit = np.array([int(hashlib.md5(str(k).encode()).hexdigest(), 16) % 2 == 0 for k in ranks.index])
    ship, sums = ranks[SHIP].values, ranks[SUMS].values

    # no-insert baseline: truth rank = base truth rank
    br = []
    for k in ranks.index:
        base = list(meta.loc[k, "base_smiles"])
        tm = canonicalize_smiles_to_ik14(str(meta.loc[k, "truth_smiles"]))
        r = 0
        for i, s in enumerate(base, 1):
            if canonicalize_smiles_to_ik14(str(s)) == tm:
                r = i
                break
        br.append(r)
    br = np.array(br)
    print("no-insert mrr25", sc(br).mean(), "mrr5", sc(br, 5).mean())
    print("ship mrr25", sc(ship).mean(), "mrr5", sc(ship, 5).mean())
    print("sum  mrr25", sc(sums).mean(), "mrr5", sc(sums, 5).mean())
    for lab, mask in (("fit", fit), ("test", ~fit), ("full", np.ones(len(br), bool))):
        d, lo, hi = boot(sc(sums[mask]) - sc(ship[mask]), np.zeros(mask.sum()))
        d5, lo5, hi5 = boot(sc(sums[mask], 5) - sc(ship[mask], 5), np.zeros(mask.sum()))
        print(f"sum-max {lab}: mrr25 {d:+.5f} [{lo:+.5f},{hi:+.5f}]  mrr5 {d5:+.5f} [{lo5:+.5f},{hi5:+.5f}]")

    # rows changed by sum vs max
    ch = np.where(sums != ship)[0]
    print("\nsum-vs-max changed rows:")
    for i in ch:
        k = ranks.index[i]
        print(f"  {k} base_rank {br[i]} ship {ship[i]} sum {sums[i]} "
              f"delta {sc(sums[i]) - sc(ship[i]):+.4f} half {'fit' if fit[i] else 'test'}")
    print("wins sum", int((sc(sums) > sc(ship)).sum()), "losses", int((sc(sums) < sc(ship)).sum()))

    # shipped twin promotions: rank < shifted base rank
    POS = (2, 4, 6, 8, 10)

    def shifted(r):
        if r == 0:
            return 0
        out, bi, ni = [], 0, 0
        while bi < 25 or ni < 5:
            rank = len(out) + 1
            if rank in POS and ni < 5:
                out.append(("n", ni)); ni += 1
            elif bi < 25:
                out.append(("b", bi)); bi += 1
            else:
                break
        return out.index(("b", r - 1)) + 1

    print("\nshipped twin promotions:")
    for i, k in enumerate(ranks.index):
        exp = shifted(br[i])
        if ship[i] != exp:
            print(f"  {k} base_rank {br[i]} expected {exp} got {ship[i]} "
                  f"sum {sums[i]} pseudo_t0.6 {ranks.loc[k, 'train+pseudo|max|allow|t0.60|none0.00']}")

    # forced pseudo pick on the fit half
    ps = cfg[cfg["src"] == "train+pseudo"].copy()
    ps["mrr_fit"] = [sc(ranks.loc[fit, cid].values).mean() for cid in ps.index]
    ps["fired_fit"] = [int(info.loc[ranks.index[fit], :].shape[0]) * 0 for cid in ps.index]
    # fired from eval.json
    ev = json.loads((OUT / "eval.json").read_text())
    fired = {r["id"]: r["fired_fit"] for r in ev["table"]}
    ps["fired_fit"] = [fired[cid] for cid in ps.index]
    grank = {"none": 0, "agree": 1, "nb_margin": 2, "nb_top1cos": 3, "t_margin": 4}
    ps["grank"] = ps["gate"].map(grank)
    ps = ps.sort_values(["mrr_fit", "fired_fit", "tau", "grank"],
                        ascending=[False, True, False, True])
    pick = ps.index[0]
    print("\nforced pseudo pick:", pick, "fit mrr", ps.iloc[0]["mrr_fit"],
          "fired_fit", ps.iloc[0]["fired_fit"])
    v = ranks[pick].values
    sv = np.where((v >= 1) & (v <= 25), 1.0 / np.maximum(v, 1), 0.0)
    ss = np.where((ship >= 1) & (ship <= 25), 1.0 / np.maximum(ship, 1), 0.0)
    for lab, mask in (("fit", fit), ("test", ~fit), ("full", np.ones(len(br), bool))):
        d, lo, hi = boot(sc(v[mask]) - sc(ship[mask]), np.zeros(mask.sum()))
        print(f"  {lab}: mrr {sc(v[mask]).mean():.5f} delta {d:+.5f} [{lo:+.5f},{hi:+.5f}] "
              f"wins {int((sv[mask] > ss[mask]).sum())} losses {int((sv[mask] < ss[mask]).sum())}")


if __name__ == "__main__":
    main()
