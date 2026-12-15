"""Gate -> pseudo-pool table (no RDKit): how many source->target pairs each gate delivers,
and how many of them carry a correct label."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

S = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_self")
gp = pd.read_parquet(S / "gate_probe.parquet").set_index("key")
pairs = pd.read_parquet(S / "pairs.parquet")
pop = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\big_depth_population.parquet")
print("distinct raw keys", pop.key.nunique(), "distinct sanpier keys", pop.sanpier_key.nunique())
pairs = pairs[pairs.cos >= 0.6]
adj = {}
for r in pairs.itertuples(index=False):
    adj.setdefault(r.a, []).append((r.b, r.cos))
    adj.setdefault(r.b, []).append((r.a, r.cos))
truthy = set(gp.index[gp.exact == 1])
print("queries with a correct base rank-1:", sorted(truthy))

gates = {}
for col in ("gap_z", "z1", "agree"):
    for q in (10, 20, 30, 50):
        gates[f"{col}_top{q}"] = set(gp.index[gp[col] >= gp[col].quantile(1 - q / 100)])
gates["agree_ge0.3"] = set(gp.index[gp.agree >= 0.3])
gates["agree_ge0.4"] = set(gp.index[gp.agree >= 0.4])
gates["agree_ge0.5"] = set(gp.index[gp.agree >= 0.5])
gates["none"] = set(gp.index)
print("%-18s %4s %5s %7s %8s %8s %8s" % ("gate", "n", "exact", "prec", "pairs", "targets", "correct"))
for name, g in gates.items():
    n = len(g)
    ex = len(g & truthy)
    cnt = tgt = corr = 0
    for t in gp.index:
        src = sorted(set([q for q, c in adj.get(t, []) if q in g and q != t]))
        if src:
            tgt += 1
            cnt += len(src)
            corr += len([q for q in src if q in truthy])
    print("%-18s %4d %5d %7.2f %8d %8d %8d" % (name, n, ex, ex / max(n, 1), cnt, tgt, corr))
