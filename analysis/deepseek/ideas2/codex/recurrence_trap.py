"""Falsify a batch-level candidate-recurrence trap on the v69-fair judge.

The feature is unsupervised: count how often each candidate key occurs in any
query's shipped top-25, then swap rank 1 with rank 2 when the rank-1 key occurs
in at least two query lists. Outcomes are scored only after the rule is fixed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[4]
FAIRS = [ROOT / "work" / f"out_v69-fair{i}" / "rank_rows.parquet" for i in range(3)]
OUT = Path(__file__).resolve().parent


def half(mid: str) -> str:
    return "fit" if (int(hashlib.md5(mid.encode()).hexdigest(), 16) & 1) == 0 else "test"


def truth_rank(frame: pd.DataFrame) -> int:
    rows = frame.loc[frame["is_truth"].astype(bool), "sub_rank"]
    if rows.empty:
        return 99
    return int(rows.iloc[0])


def score(tr: int, swapped: bool) -> float:
    if swapped and tr == 1:
        return 0.5
    if swapped and tr == 2:
        return 1.0
    return 1.0 / tr if 1 <= tr <= 25 else 0.0


def main() -> None:
    frames = []
    for path in FAIRS:
        frame = pq.read_table(path).to_pandas()
        frame["fair"] = path.parent.name
        frames.append(frame)
    all_rows = pd.concat(frames, ignore_index=True)
    top = all_rows.loc[all_rows["sub_rank"].between(1, 25)].copy()
    recurrence = top["key"].value_counts()
    r1 = top.loc[top["sub_rank"] == 1, ["mid", "key"]].copy()
    r1["recurrence"] = r1["key"].map(recurrence).astype(int)
    firing = set(r1.loc[r1["recurrence"] >= 2, "mid"])

    rows = []
    for mid, group in all_rows.groupby("mid", sort=True):
        tr = truth_rank(group)
        fire = mid in firing
        rows.append(
            {
                "mid": mid,
                "fair": str(group["fair"].iloc[0]),
                "half": half(mid),
                "truth_rank": tr,
                "fire": fire,
                "base_mrr": score(tr, False),
                "arm_mrr": score(tr, fire),
                "delta": score(tr, fire) - score(tr, False),
            }
        )
    out = pd.DataFrame(rows)

    def summary(sub: pd.DataFrame) -> dict:
        fired = sub[sub.fire]
        rng = __import__("numpy").random.default_rng(0)
        base = sub.base_mrr.to_numpy()
        delta = sub.delta.to_numpy()
        idx = rng.integers(0, len(sub), size=(10000, len(sub)))
        boot = delta[idx].mean(axis=1)
        return {
            "n": int(len(sub)),
            "fired": int(len(fired)),
            "wins": int((fired.delta > 0).sum()),
            "losses": int((fired.delta < 0).sum()),
            "ties": int((fired.delta == 0).sum()),
            "base_mrr": float(sub.base_mrr.mean()),
            "arm_mrr": float(sub.arm_mrr.mean()),
            "delta_mrr": float(sub.delta.mean()),
            "delta_ci95": [float(__import__("numpy").quantile(boot, 0.025)), float(__import__("numpy").quantile(boot, 0.975))],
        }

    result = {
        "rule": "swap rank 1 and rank 2 iff rank-1 key occurs in >=2 shipped top-25 lists across all 234 queries",
        "recurring_rank1": r1.loc[r1.recurrence >= 2].to_dict("records"),
        "all": summary(out),
        "fit": summary(out[out.half == "fit"]),
        "test": summary(out[out.half == "test"]),
        "by_fair": {name: summary(out[out.fair == name]) for name in sorted(out.fair.unique())},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "recurrence_trap_rows.csv", index=False)
    (OUT / "recurrence_trap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
