"""AN-XMODEL step 1: build the per-molecule bench table from the SIM rank_rows dumps.

Bench = an_hedge.md instrument B: work/out_v66-sim{0,1,2} (the 307 real final-25 lists), raw
final_rank order (no analog overlay - that is a separate shipped rule, an_hedge). The dump stores
per-family ranks of the SAME candidates: v_rank (engine-1 neural pipeline list), e_rank (engine-2
prvsiyan two-ranker list), pc_rank (PubChem popularity), gl (GLACIER score), ice (ICEBERG, 3% cover
in SIM -> declared unmeasurable). truth rank = sim_ranks.csv (the notebook's own official scoring).

Emits work/an_xmodel_bench.json: per molecule {mid, half, ship list, truth_rank, family picks with
their submitted position and truth flag}.

Run: py -3.14 -X utf8 analysis/deepseek/an_xmodel_build.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def main():
    truth = {}
    for k in range(3):
        st = pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv")
        st["mid"] = st.mid.astype(str)
        for r in st.drop_duplicates("mid").itertuples(index=False):
            truth[r.mid] = r.smiles
    ranks = {}
    for k in range(3):
        sr = pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_ranks.csv")
        sr["mid"] = sr.mid.astype(str)
        for r in sr.itertuples(index=False):
            ranks[r.mid] = int(r.rank)

    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                    for k in range(3)], ignore_index=True)
    print("rank_rows", rk.shape, "mids", rk.mid.nunique())

    rows, mism = [], 0
    for mid, g in rk.groupby("mid"):
        mid = str(mid)
        if mid not in ranks:
            continue
        g = g.copy()
        # submitted order: sub_rank is the position in the final submission.csv (the official list)
        lst = g[g.sub_rank <= 25].sort_values("sub_rank")
        ship = [str(s) for s in lst.smiles]
        if not ship:
            continue
        # cross-check final_rank vs sub_rank ordering
        fr = g[g.final_rank <= 25].sort_values("final_rank").smiles.tolist()
        if [str(s) for s in fr] != ship:
            mism += 1
        tr = ranks[mid]
        truth_row = g[g.is_truth == 1]
        # family picks: the family's own rank-1 candidate, wherever the fusion placed it
        def pick(col, by_score=False):
            if by_score:
                gg = g[g[col].notna()]
                if not len(gg):
                    return None
                r = gg.loc[gg[col].idxmax()]
            else:
                gg = g[g[col] == 1]
                if not len(gg):
                    return None
                r = gg.iloc[0]
            sub = int(r.sub_rank) if r.sub_rank <= 25 else 0
            return dict(smiles=str(r.smiles), sub_rank=sub, is_truth=int(r.is_truth),
                        fused_rank=int(r.fused_rank))
        picks = {"e1": pick("v_rank"), "e2": pick("e_rank"), "pc": pick("pc_rank"),
                 "gl": pick("gl", by_score=True)}
        # per-position truth flags over the submitted list (>=1 row can carry the metric identity)
        flags = [int(v) for v in lst.is_truth]
        rows.append(dict(mid=mid, half=half(mid), n=len(ship), ship=ship, truth_flags=flags,
                         truth_rank=tr, n_truth_rows=int(len(truth_row)), picks=picks))
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("ship", "picks", "truth_flags")}
                       for r in rows])
    dup = sum(1 for r in rows if sum(r["truth_flags"]) > 1)
    print("molecules with >1 truth-identity row in the 25-list:", dup)
    print("molecules with truth+list:", len(df))
    print("final_rank vs sub_rank mismatches:", mism)
    print("truth present in list:", float((df.truth_rank > 0).mean()))
    print("is_truth rows per molecule:", df.n_truth_rows.value_counts().to_dict())
    print("MRR@25 shipped (official sim_ranks):", round(float(np.where(df.truth_rank > 0, 1 / df.truth_rank, 0).mean()), 5))
    print("top1:", round(float((df.truth_rank == 1).mean()), 4))
    print("half counts:", df.half.value_counts().to_dict())
    for fam in ("e1", "e2", "pc", "gl"):
        have = sum(1 for r in rows if r["picks"][fam])
        agree = sum(1 for r in rows if r["picks"][fam] and r["picks"][fam]["smiles"] == r["ship"][0])
        print(f"family {fam}: pick exists {have}/{len(rows)}, agrees with ship {agree}")
    (W / "an_xmodel_bench.json").write_text(json.dumps(dict(n=len(rows), rows=rows), indent=1),
                                            encoding="utf-8")
    print("saved", W / "an_xmodel_bench.json")


if __name__ == "__main__":
    main()
