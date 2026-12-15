"""Crash-isolated probe: identity multiplicity across all rank_rows rows."""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\formulainj\_frozen\cells")
import f47

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")


def key(s):
    try:
        return f47.canonicalize_smiles_to_ik14(s)
    except Exception:
        return None


for tag in ("v69-fair0", "v69-fair1", "v69-fair2"):
    p = ROOT / f"work/out_{tag}/rank_rows.parquet"
    d = pd.read_parquet(p)
    nmulti = excess = 0
    ex = []
    mids = list(dict.fromkeys(d.mid))
    print("\n==", tag, d.shape, "mids", len(mids), flush=True)
    for n, mid in enumerate(mids):
        g = d[d.mid == mid]
        offs = [key(str(s)) for s in g.smiles]
        c = Counter(k for k in offs if k)
        e = len([k for k in offs if k]) - len(c)
        if any(v > 1 for v in c.values()):
            nmulti += 1
            excess += e
            if len(ex) < 4:
                grp = sorted([(kk, v) for kk, v in c.items() if v > 1], key=lambda x: -x[1])[:2]
                ex.append(dict(mid=str(mid), rows=len(offs), excess=e, groups=grp,
                               ranks=[int(r) for r in g.final_rank.tolist()][:40]))
        if n % 20 == 0:
            print(" ...", n, "/", len(mids), flush=True)
    print(tag, "molecules with identity multiplicity:", nmulti, "/", len(mids), "excess rows", excess)
    print("examples", ex, flush=True)
