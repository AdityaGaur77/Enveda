"""AN-MIX step 1: per-row truth ranks for the fixed-position plans on the 307 SIM rows.

Same scoring path as an_slots_score.py (deployed cell: max_j cos^4 * Tanimoto, top-5 new at
the plan's slots, dedupe by stereo-stripped canonical SMILES, truth located by the frozen
metric key).  The only change is the rule list: arbitrary fixed position plans, not just the
old 5/3/2/1/7/rank-1 sets.

Writes work/an_mix_present_plans.json.
"""
import json
import sys
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = HERE / "work"

import an_slots_score as base  # noqa: E402  (_init, score_task, merge, _metric, _canon_safe)

PLANS = {
    "shipped5": (2, 4, 6, 8, 10),
    "p3_57911": (3, 5, 7, 9, 11),
    "deep6_10": (6, 7, 8, 9, 10),
    "deep11_15": (11, 12, 13, 14, 15),
    "one2": (2,),
    "two_2_6789": (2, 6, 7, 8, 9),
    "two_2_78910": (2, 7, 8, 9, 10),
    "two_2_891011": (2, 8, 9, 10, 11),
    "two_2_10111213": (2, 10, 11, 12, 13),
    "two_2_12131415": (2, 12, 13, 14, 15),
    "two_2_4": (2, 4),
    "three_2_4_6": (2, 4, 6),
    "p3_6789": (3, 6, 7, 8, 9),
    "p3_78910": (3, 7, 8, 9, 10),
    "p4_891011": (4, 8, 9, 10, 11),
    "five_2_6": (2, 3, 4, 5, 6),
    "mid_4_8": (4, 5, 6, 7, 8),
    "one6": (6,),
    "two_2_6": (2, 6),
    "spread_2_5_8_11_14": (2, 5, 8, 11, 14),
    "deep_7_11": (7, 8, 9, 10, 11),
    "shipped5_plus": (2, 4, 6, 8, 10),
}


def main():
    st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
    st["mid"] = st.mid.astype(str)
    st["metric"] = st.smiles.map(base._metric)
    truth = st.drop_duplicates("mid").set_index("mid")
    truth_canon = {m: base._canon_safe(s) for m, s in truth.smiles.items()}
    truth_metric = {m: v for m, v in truth.metric.items() if isinstance(v, str)}

    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                    for k in range(3)], ignore_index=True)
    base_list = {}
    for mid, g in rk.groupby("mid"):
        g = g[g.final_rank <= 25].sort_values("final_rank")
        base_list[str(mid)] = [str(s) for s in g.smiles]
    base_rank = {str(r.mid): int(r.final_rank) for r in rk[rk.is_truth == 1].itertuples()}

    nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
    anc = {}
    for r in nb.itertuples(index=False):
        anc.setdefault(str(r.key), []).append((float(r.modcos) ** 4, str(r.smiles), str(r.qadduct),
                                               float(r.qprec)))
    top1_cos = {str(r.key): float(r.modcos) for r in nb[nb.prank == 1].itertuples(index=False)}
    keys = [k for k in base_list if k in truth_metric and k in anc]
    tasks = []
    for k in keys:
        sign = -1.00728 if anc[k][0][2].endswith("+") else 1.00728
        neutral = anc[k][0][3] + sign
        tasks.append((k, neutral, [(w, s) for w, s, _, _ in anc[k]], truth_canon.get(k, ""),
                      truth_metric.get(k, "")))
    print("tasks", len(tasks), flush=True)
    t0 = time.time()
    with Pool(8, initializer=base._init) as P:
        res = P.map(base.score_task, tasks, chunksize=2)
    print("scored", sum(1 for r in res if not r.get("error")), "wall", round(time.time() - t0, 1), flush=True)

    rows = []
    for r in res:
        k = r["key"]
        if r.get("error") or k not in base_list:
            continue
        b = base_list[k]
        bcanon = {base._canon_safe(s) for s in b}
        new = []
        for c in r["top"]:
            if len(new) >= 5:
                break
            if c["canon"] in bcanon or c["canon"] in {base._canon_safe(x) for x in new}:
                continue
            new.append(c["smiles"])
        tm = truth_metric.get(k)
        # truth's rank among the inserted candidates, by the frozen metric key
        tj_metric = 0
        for i, smi in enumerate(new, 1):
            if base._metric(smi) == tm:
                tj_metric = i
                break
        row = dict(key=k, base_rank=base_rank.get(k, 0), n_rows=r["n_rows"], n_cand=r["n_cand"],
                   n_anchor=r["n_anchor"], n_new=len(new), top1_cos=top1_cos.get(k, 0.0),
                   n_agree=r["n_agree"], top1_score=r["top1_score"], top2_score=r["top2_score"],
                   gap=r["gap"], truth_rank=r["truth_rank"], tj_metric=tj_metric)
        for name, pos in PLANS.items():
            merged = base.merge(b, new, pos)
            pos_of_truth = 0
            for i, smi in enumerate(merged, 1):
                if base._metric(smi) == tm:
                    pos_of_truth = i
                    break
            row["r_" + name] = pos_of_truth
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("key")
    out = dict(n=len(df), plans={k: list(v) for k, v in PLANS.items()},
               wall_secs=time.time() - t0, rows=df.to_dict("records"))
    (W / "an_mix_present_plans.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    def mrr(x):
        x = np.asarray(x, float)
        return float(np.mean(np.where((x >= 1) & (x <= 25), 1 / np.maximum(x, 1), 0)))

    print("\nrow n", len(df), "tj_metric>0", int((df.tj_metric > 0).sum()),
          "base_rank==0", int((df.base_rank == 0).sum()))
    rb = df.base_rank.astype(float).values
    print(f"{'plan':22s} MRR@25   d_vs_base")
    mb = mrr(rb)
    for name in PLANS:
        v = mrr(df["r_" + name].values)
        print(f"{name:22s} {v:.5f}  {v - mb:+.5f}")
    print("base", round(mb, 5), "saved", W / "an_mix_present_plans.json")


if __name__ == "__main__":
    main()
