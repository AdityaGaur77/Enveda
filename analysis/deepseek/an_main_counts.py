"""Counts for the an_main.md instrument paragraph."""
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
SIM = ROOT / "work"

tot = with_sp = kept = 0
for k in (0, 1, 2):
    rows = pd.read_parquet(SIM / f"out_v66-sim{k}" / "rank_rows.parquet")
    rows["mid"] = rows.mid.astype(str)
    mids = sorted(rows.mid.unique())
    sp = pd.read_parquet(SIM / "msgpt" / f"sim{k}_test.parquet")
    spmids = set(sp.molecule_id.astype(str))
    sel = rows[rows.final_rank <= 25].sort_values(["mid", "final_rank"])
    bad = 0
    for mid, g in sel.groupby("mid"):
        if (g.is_truth.to_numpy() == 1).sum() != 1:
            bad += 1
            print(f"  dropped shard {k} {mid}: n {len(g)} truth rows {(g.is_truth == 1).sum()}")
    tot += len(mids)
    with_sp += sum(1 for m in mids if m in spmids)
    kept += len(sel.mid.unique()) - bad
    print(f"shard {k}: mids {len(mids)}  in msgpt test {sum(1 for m in mids if m in spmids)}"
          f"  final_rank<=25 mids {len(sel.mid.unique())}  dropped {bad}")
print(f"total mids {tot}  with msgpt rows {with_sp}  kept {kept}")
