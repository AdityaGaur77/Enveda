"""Quick enumeration-cost probe for the ring2 fragment set."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ce_fps_ring2 import FRAG_CAP, candidate_fragments  # noqa: E402


def main() -> None:
    rows = []
    for fair in range(3):
        d = pd.read_parquet(ROOT / f"work/out_v69-fair{fair}/rank_rows.parquet")
        d["fair"] = fair
        rows.append(d)
    d = pd.concat(rows, ignore_index=True).sort_values(["mid", "final_rank"], kind="stable")
    d = d.groupby("mid", sort=False, group_keys=False).head(25)
    mids = ["m_s15522", "m_sb9c6c", "m_s602c6", "m_s012ac", "m_s08636",
            "m_s53e0e", "m_s243e2", "m_s067de"]
    for mid in mids:
        smis = d[d.mid == mid].smiles.drop_duplicates().tolist()
        t0 = time.perf_counter()
        stats = [candidate_fragments(s) for s in smis]
        dt = time.perf_counter() - t0
        ok = [x for x in stats if x]
        mx = max((x[1]["n_frags"] for x in ok), default=0)
        mk2 = max((x[1]["n_frags_k2"] for x in ok), default=0)
        pairs = max((x[1]["n_ring_pairs"] for x in ok), default=0)
        nat = max((x[1]["n_atoms"] for x in ok), default=0)
        capped = sum(x[1]["capped"] > 0 for x in ok)
        print(f"{mid:8s} cand={len(smis):2d} atoms={nat:3d} pairs={pairs:4d} "
              f"max_frags={mx:4d} max_k2={mk2:4d} capped={capped} "
              f"{dt:6.2f}s total {dt/max(len(smis),1):5.2f}s/cand cap={FRAG_CAP}")


if __name__ == "__main__":
    main()
