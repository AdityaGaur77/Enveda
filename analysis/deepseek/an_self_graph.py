"""Graph-only stats (pandas, no RDKit) for the AN-SELF report."""
import json
from pathlib import Path

import pandas as pd

S = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_self")
pairs = pd.read_parquet(S / "pairs.parquet")
gp = pd.read_parquet(S / "gate_probe.parquet").set_index("key")
print("queries", len(gp), "pairs", len(pairs), "max cos %.3f" % pairs.cos.max())
for tau in (0.5, 0.6, 0.7, 0.8):
    e = pairs[pairs.cos >= tau]
    ends = pd.concat([e.a, e.b])
    print("tau %.1f edges %3d queries_with_edge %2d max_degree %d" % (
        tau, len(e), ends.nunique(), ends.value_counts().max() if len(e) else 0))
print("\ntop-2 correct-label queries on the graph:")
ok = list(gp.index[gp.exact == 1])
e6 = pairs[pairs.cos >= 0.6]
for k in ok:
    nb = e6[(e6.a == k) | (e6.b == k)]
    print("  ", k, "degree@0.6", len(nb), "all-edge degree", int(((pairs.a == k) | (pairs.b == k)).sum()))
print("\ndegree distribution @0.6")
ends = pd.concat([e6.a, e6.b])
d = ends.value_counts()
print(d.value_counts().sort_index().to_dict())
print("\nqueries whose nearest in-graph truth is >=0.5 similar: (from oracle-arm usage) n/a here")
out = dict(n_pairs=int(len(pairs)), max_cos=float(pairs.cos.max()),
           edges={str(t): dict(n=int((pairs.cos >= t).sum()),
                               queries=int(pd.concat([pairs[pairs.cos >= t].a,
                                                      pairs[pairs.cos >= t].b]).nunique()))
                  for t in (0.5, 0.6, 0.7)},
           correct_label_deg={k: int(((pairs.a == k) | (pairs.b == k)).sum()) for k in ok},
           deg06=d.value_counts().sort_index().to_dict())
(S / "graph_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
