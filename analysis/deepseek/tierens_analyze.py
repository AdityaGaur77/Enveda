"""TIERENS analyze: ensembles + metrics + CIs from tierens_window_scores.parquet."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
SC = ROOT / "analysis/deepseek/out_class3/tierens_run.json"
NAMES = ["sanpier", "fpnet", "v80", "nn2s1"]


def boot(x, n=20000):
    x = np.asarray(x, float)
    idx = np.random.default_rng(23).integers(0, len(x), size=(n, len(x)))
    bs = x[idx].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    df = pd.read_parquet(WORK / "tierens_window_scores.parquet")
    slots = np.array([2, 4, 6, 8, 10], float)
    SCF = 0.4 * 0.887
    arms = [(n,) for n in NAMES] + [c for c in itertools.combinations(NAMES, 2)] \
        + [c for c in itertools.combinations(NAMES, 3)] + [tuple(NAMES)]

    def zmean(g, members):
        acc = np.zeros(len(g))
        cnt = np.zeros(len(g))
        for t in members:
            v = g[t].to_numpy(float)
            ok = np.isfinite(v)
            if ok.sum() < 2:
                continue
            mu, sd = v[ok].mean(), v[ok].std() or 1.0
            acc[ok] += (v[ok] - mu) / sd
            cnt += ok
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    def rkmean(g, members):
        acc = np.zeros(len(g))
        cnt = np.zeros(len(g))
        for t in members:
            v = g[t].to_numpy(float)
            ok = np.isfinite(v)
            if ok.sum() < 2:
                continue
            order = v[ok].argsort()[::-1]
            rk = np.empty(int(ok.sum()))
            rk[order] = np.arange(1, int(ok.sum()) + 1) / ok.sum()
            tmp = np.full(len(g), np.nan)
            tmp[np.where(ok)[0]] = rk
            acc += np.nan_to_num(tmp, nan=0.0)
            cnt += ok
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    table = {}
    per_arm_rank = {}
    for arm in arms:
        ranks, gains, mrr25 = [], [], []
        for mid, g in df.groupby("mid", sort=False):
            d = zmean(g, arm) if len(arm) > 1 else g[arm[0]].to_numpy(float)
            order = np.argsort(-np.nan_to_num(d, nan=-np.inf), kind="stable")
            keys = g.pck.to_numpy()
            hit = [i for i in order if keys[i] == mid]
            rk = (hit[0] + 1) if hit else 10 ** 6
            ranks.append(rk)
            gains.append(1.0 / slots[rk - 1] if rk <= 5 else 0.0)
            mrr25.append(1.0 / rk if rk <= 25 else 0.0)
        ranks = np.array(ranks, float)
        g = np.array(gains) * SCF
        m, lo, hi = boot(g)
        table["+".join(arm)] = dict(
            median_rank=float(np.median(ranks)), recall5=float((ranks <= 5).mean()),
            recall25=float((ranks <= 25).mean()), mrr25=float(np.mean(mrr25)),
            merge5=round(m, 4), merge5_lo=round(lo, 4), merge5_hi=round(hi, 4))
        per_arm_rank["+".join(arm)] = ranks
    print(f"{'arm':38s} {'medrank':>8s} {'rec@5':>7s} {'rec@25':>7s} {'MRR@25':>8s}  5-slot merge (board)")
    for a, v in sorted(table.items(), key=lambda kv: -kv[1]["merge5"]):
        print(f"{a:38s} {v['median_rank']:8.0f} {v['recall5']:7.3f} {v['recall25']:7.3f} "
              f"{v['mrr25']:8.4f}  {v['merge5']:+.4f} [{v['merge5_lo']:+.4f},{v['merge5_hi']:+.4f}]")

    print("\n paired bootstrap (20k), merge5(arm) - merge5(sanpier):")
    rng = np.random.default_rng(23)
    san = np.array([1.0 / slots[r - 1] if r <= 5 else 0.0
                    for r in per_arm_rank["sanpier"]]) * SCF
    idx = rng.integers(0, len(san), size=(20000, len(san)))
    pairs = {}
    for arm in arms:
        if arm == ("sanpier",):
            continue
        cur = np.array([1.0 / slots[r - 1] if r <= 5 else 0.0
                        for r in per_arm_rank["+".join(arm)]]) * SCF
        d = (cur[idx] - san[idx]).mean(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        pairs["+".join(arm)] = dict(delta=round(float(cur.mean() - san.mean()), 4),
                                    lo=round(float(lo), 4), hi=round(float(hi), 4))
        print(f"  {'+'.join(arm):36s} {cur.mean()-san.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")

    json.dump(dict(arms=table, pairs=pairs, n=int(df.mid.nunique())),
              open(SC, "w"), indent=1)
    print("\nwrote", SC)


if __name__ == "__main__":
    main()
