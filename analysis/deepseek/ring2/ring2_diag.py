"""Diagnostics: did the ring cuts fire, and what do they do on the T2 pairs?"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from ce_fps_ring2 import candidate_fragments  # noqa: E402

ISO = ROOT / "analysis/deepseek/work/iso75_final.csv"


def tie_rank(scores: np.ndarray, t: int) -> float:
    v = float(scores[t])
    higher = int(np.sum(scores > v + 1e-12))
    eq = int(np.sum(np.isclose(scores, v, rtol=0.0, atol=1e-12)))
    return higher + 0.5 * (eq - 1) + 1.0


def main() -> None:
    new = pd.read_parquet(HERE / "ring2_scores.parquet")
    old = pd.read_parquet(ROOT / "analysis/outside/codex4_scores.parquet")
    m = new.merge(old[["mid", "i", "full", "coverage", "path"]], on=["mid", "i"],
                  suffixes=("_new", "_old"))
    iso = pd.read_csv(ISO)
    t2 = set(iso.loc[iso.audit_type == "T2", "mid"])
    d = m[m.mid.isin(t2)].copy()
    print("T2 rows", len(d), "mids", d.mid.nunique(), "spectra-scored rows",
          int((d.full_new > -0.5).sum()))

    # per molecule: truth rank under base / old / new, truth vs impostor coverage
    rows = []
    for mid, g in d.groupby("mid"):
        g = g.sort_values("i")
        t = int(np.flatnonzero(g.is_truth.to_numpy() == 1)[0])
        b_rank = float(g.final_rank.iloc[t])
        old_rank = tie_rank(g.full_old.to_numpy(), t)
        new_rank = tie_rank(g.full_new.to_numpy(), t)
        imp = g[g.is_truth == 0].sort_values("final_rank").iloc[0]
        rows.append({"mid": mid, "truth_ship": int(b_rank),
                     "old_score_rank": round(old_rank, 2), "new_score_rank": round(new_rank, 2),
                     "cov_t_new": round(float(g.coverage_new.iloc[t]), 3),
                     "cov_i_new": round(float(imp.coverage_new), 3),
                     "cov_t_old": round(float(g.coverage_old.iloc[t]), 3),
                     "cov_i_old": round(float(imp.coverage_old), 3),
                     "nuniq_new": g.full_new.nunique(), "nuniq_old": g.full_old.nunique(),
                     "k2": int(g.n_frags.max())})
    out = pd.DataFrame(rows).sort_values("mid")
    print(out.to_string(index=False))

    # fragment mass overlap for truth vs rank-1 impostor
    raw = []
    for fair in range(3):
        x = pd.read_parquet(ROOT / f"work/out_v69-fair{fair}/rank_rows.parquet")
        x["fair"] = fair
        raw.append(x)
    raw = pd.concat(raw, ignore_index=True).sort_values(["mid", "final_rank"], kind="stable")
    raw = raw.groupby("mid", sort=False, group_keys=False).head(25).reset_index(drop=True)
    smi_map = {}
    for mid, gg in raw.groupby("mid", sort=False):
        for i, smi in enumerate(gg.smiles.tolist()):
            smi_map[(mid, i)] = smi

    frag_rows = []
    for mid, g in d.groupby("mid"):
        trow = g[g.is_truth == 1].iloc[0]
        irow = g[g.is_truth == 0].sort_values("final_rank").iloc[0]
        ms = {}
        for tag, smi in (("t", smi_map[(mid, int(trow.i))]), ("i", smi_map[(mid, int(irow.i))])):
            got = candidate_fragments(smi)
            ms[tag] = set(round(x[0], 3) for x in got[0]) if got else set()
        frag_rows.append({"mid": mid,
                          "t_only": len(ms["t"] - ms["i"]),
                          "i_only": len(ms["i"] - ms["t"]),
                          "shared": len(ms["t"] & ms["i"])})
    fo = pd.DataFrame(frag_rows)
    print("\nfragment mass sets truth vs rank-1 impostor")
    print(fo.to_string(index=False))
    print("\ntotals t_only/i_only shared:", int(fo.t_only.sum()), int(fo.i_only.sum()),
          int(fo.shared.sum()))


if __name__ == "__main__":
    main()
