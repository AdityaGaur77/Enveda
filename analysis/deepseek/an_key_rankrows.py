"""Is rank_rows pre-dedup? Count official-identity multiplicity across ALL rows per molecule."""
import sys
from pathlib import Path
from collections import Counter

import pandas as pd

sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\formulainj\_frozen\cells")
from f47 import canonicalize_smiles_to_ik14

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

for tag in ("v69-fair",):
    for k in range(3):
        p = ROOT / f"work/out_{tag}{k}/rank_rows.parquet"
        if not p.exists():
            print("missing", p)
            continue
        d = pd.read_parquet(p)
        print("\n==", p.relative_to(ROOT), d.shape)
        print(d.columns.tolist())
        print("mids", d.mid.nunique())
        # dedup multiplicity within each molecule over all rows
        nmulti = 0
        excess = 0
        nfull = 0
        examples = []
        for mid, g in d.groupby("mid"):
            smis = g.smiles.astype(str).tolist()
            keys = g.key.astype(str).tolist() if "key" in g else [None] * len(smis)
            offs = [canonicalize_smiles_to_ik14(s) for s in smis]
            c = Counter(k for k in offs if k)
            e = len([k for k in offs if k]) - len(c)
            if any(v > 1 for v in c.values()):
                nmulti += 1
                excess += e
                if len(examples) < 3:
                    grp = {kk: v for kk, vv in c.items() if vv > 1 for v in [vv]}
                    examples.append(dict(mid=str(mid), n_rows=len(smis), excess=e,
                                         groups=sorted(grp.items(), key=lambda x: -x[1])[:3]))
            if len(smis) >= 25:
                nfull += 1
        print("molecules with any identity multiplicity (all rows):", nmulti, "of", d.mid.nunique(),
              "excess rows:", excess)
        print("example duplicate-identity molecules:", examples)

# also check v66 sim rows for identity multiplicity across all rows
rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                for k in range(3)], ignore_index=True)
print("\n== v66 sim rank_rows", rk.shape, "mids", rk.mid.nunique(), "cols", rk.columns.tolist())
nmulti = excess = 0
ex = []
for mid, g in rk.groupby("mid"):
    offs = [canonicalize_smiles_to_ik14(str(s)) for s in g.smiles]
    c = Counter(k for k in offs if k)
    e = len([k for k in offs if k]) - len(c)
    if any(v > 1 for v in c.values()):
        nmulti += 1
        excess += e
        if len(ex) < 5:
            ex.append(dict(mid=str(mid), rows=len(offs), excess=e, rows_per_mid=len(g)))
print("v66 molecules with any identity multiplicity:", nmulti, "excess", excess)
print("examples", ex)
