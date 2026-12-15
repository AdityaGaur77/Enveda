"""AN-SELF2 diag: who is on the pseudo graph, and is a neighbour's rank-1 the target's answer?"""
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


def main():
    pairs = pd.read_parquet(OUT / "pairs.parquet")
    meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
    pairs = pairs[pairs.a.isin(meta.index) & pairs.b.isin(meta.index)]
    ids = {k: canonicalize_smiles_to_ik14(str(meta.loc[k, "truth_smiles"])) for k in meta.index}
    r1id = {k: canonicalize_smiles_to_ik14(str(meta.loc[k, "base_rank1"])) for k in meta.index}
    print("qa truth ids unique", len(set(ids.values())), "/", len(ids))
    print("base rank1 exact", int(sum(1 for k in ids if r1id[k] == ids[k])), "/", len(ids))

    # undirected edges: for edge (a,b) both directions
    edges = []
    for r in pairs.itertuples(index=False):
        edges.append((r.a, r.b, r.cos))
        edges.append((r.b, r.a, r.cos))
    e = pd.DataFrame(edges, columns=["t", "q", "cos"])
    e["label_is_t_truth"] = [r1id[q] == ids[t] for t, q in zip(e.t, e.q)]
    e["label_is_q_truth"] = [r1id[q] == ids[q] for q, _ in zip(e.q, e.t)]
    e["deg"] = 0
    for tau in (0.5, 0.6, 0.7):
        s = e[e.cos >= tau]
        n_t = s.t.nunique()
        print(f"\ntau {tau}: directed edges {len(s)}, targets {n_t}, "
              f"label==t truth {int(s.label_is_t_truth.sum())}, "
              f"label correct-for-q {int(s.label_is_q_truth.sum())} "
              f"({s.label_is_q_truth.mean():.3f}), "
              f"max degree {s.groupby('t').size().max()}, "
              f"median degree {s.groupby('t').size().median()}")
        buckets = [(tau, 0.6), (0.6, 0.7), (0.7, 1.01)] if tau <= 0.6 else [(tau, 0.7), (0.7, 1.01)]
        for lo, hi in buckets:
            b = s[(s.cos >= lo) & (s.cos < hi)]
            if not len(b):
                continue
            print(f"  cos {lo:.1f}-{hi:.1f}: n={len(b):4d} "
                  f"P(label==t truth)={b.label_is_t_truth.mean():.4f} "
                  f"P(label correct for q)={b.label_is_q_truth.mean():.3f}")
    # which targets have the max label precision
    s = e[e.cos >= 0.6]
    print("\ntargets with >=1 edge >=0.6:", s.t.nunique())
    print("targets with a label that is their own truth:", s[s.label_is_t_truth].t.nunique())


if __name__ == "__main__":
    main()
