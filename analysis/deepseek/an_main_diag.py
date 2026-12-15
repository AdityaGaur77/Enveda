"""TASK_AN_MAIN diagnostics: what the two evidence channels actually look like on the SIM main list."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import an_main_bench as mb  # noqa: E402

OUT = ROOT / "analysis/deepseek/work/anmain"
SIM = ROOT / "work"


def main():
    ns = mb.cell_ns()
    graph_all, lib_all, structs_all, deltas_all, truth_all = mb.load_prep()
    mols = mb.build_lists("final_rank")

    # --- coverage / quality of the retrieval ------------------------------------------------
    lib_mids = [m["mid"] for m in mols if lib_all.get(m["mid"])]
    print(f"molecules {len(mols)}  final_rank-list molecules with library edges {len(lib_mids)}"
          f"  with graph edges {sum(1 for m in mols if graph_all.get(m['mid']))}")
    cnt = np.array([len(lib_all.get(m["mid"], [])) for m in mols])
    print("neighbours per molecule:", pd.Series(cnt).value_counts().sort_index().to_dict())
    top1 = np.array([lib_all[mid][0][1] for mid in lib_mids])
    print("top-1 neighbour cosine quantiles:",
          {q: round(float(np.quantile(top1, q)), 3) for q in (0, .1, .25, .5, .75, .9, 1)})

    # --- do the evidence channels point at the truth? ---------------------------------------
    lists = {m["mid"]: m["cands"] for m in mols}
    s_net = ns["network_scores_net"](lists, graph_all, None, None, lib_all, structs_all, deltas_all, True)
    s_ana = mb.analogue_scores(lists, lib_all, structs_all, {})

    def truth_rank(score, m):
        if m["mid"] not in score:
            return None
        s = np.asarray(score[m["mid"]], float)
        order = [m["cands"][int(i)] for i in np.argsort(-s, kind="stable")]
        return mb.rank_of(order, m["truth"])

    rows = []
    for m in mols:
        tr = mb.rank_of(m["cands"], m["truth"])
        ra = truth_rank(s_ana, m)
        rn = truth_rank(s_net, m)
        ai = m["cands"].index(m["truth"]) if m["mid"] in s_ana else None
        ni = m["cands"].index(m["truth"]) if m["mid"] in s_net else None
        rows.append(dict(mid=m["mid"], base_rank=tr, rank_A=ra, rank_N=rn,
                         A_truth=(float(s_ana[m["mid"]][ai]) if ai is not None else np.nan),
                         A_max=(float(np.max(s_ana[m["mid"]])) if ai is not None else np.nan),
                         A_median=(float(np.median(s_ana[m["mid"]])) if ai is not None else np.nan),
                         N_truth=(float(s_net[m["mid"]][ni]) if ni is not None else np.nan)))
    df = pd.DataFrame(rows)
    print("\n--- score-only rank of the truth (no rank prior) ---")
    for col in ("rank_A", "rank_N"):
        v = df[col].dropna()
        print(f"  {col}: n {len(v)}  top1 {np.mean(v == 1):.3f}  top3 {np.mean(v <= 3):.3f}"
              f"  top5 {np.mean(v <= 5):.3f}  median {v.median():.0f}")
    d = df.dropna(subset=["A_truth"])
    print("\n--- analogue score levels, n =", len(d), "---")
    print(f"  truth A mean {d.A_truth.mean():.4f}  median {d.A_truth.median():.4f}"
          f"  |  rivals' A median {d.A_median.mean():.4f}  |  truth is argmax {np.mean(d.A_truth >= d.A_max - 1e-12):.3f}")
    print(f"  truth N mean {d.N_truth.mean():.4f}  median {d.N_truth.median():.4f}")
    print("\n  rank_A vs base_rank buckets")
    d = d.assign(bucket=np.where(d.base_rank == 1, "1", np.where(d.base_rank <= 5, "2-5", "6-25")))
    print(d.groupby("bucket").agg(n=("mid", "size"), Arank_top1=("rank_A", lambda x: np.mean(x == 1)),
                                  A_truth=("A_truth", "mean"), base_rank=("base_rank", "mean")).to_string())

    # --- how much does the shipped cell move the final_rank list? ----------------------------
    lock_ref = ns["rerank_lists"](lists, ns["network_scores_net"](lists, graph_all), 0.35)
    s1 = ns["network_scores_net"](lists, graph_all, None, None, lib_all, structs_all, deltas_all, True)
    o1 = ns["rerank_lists"](lists, s1, 0.35)
    s2 = ns["network_scores_net"](lists, graph_all, None, o1, lib_all, structs_all, deltas_all, True)
    shipped = ns["lock_rank1"](lock_ref, ns["rerank_lists"](lists, s2, 0.35))
    changed = sum(1 for m in mols if shipped[m["mid"]] != m["cands"])
    print(f"\nshipped cell on the final_rank list: changed lists {changed}/{len(mols)}")

    df.to_parquet(OUT / "an_main_diag.parquet", index=False)
    print("wrote", OUT / "an_main_diag.parquet")


if __name__ == "__main__":
    main()
