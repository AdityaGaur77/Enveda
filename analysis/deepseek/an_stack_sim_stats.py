"""AN-STACKAUDIT: paired bootstrap for the SIM stack bench and an identity cross-check.

Loads work/an_stack_sim.json, drops error rows, and reports each arm's MRR@25 plus the paired
bootstrap delta vs the shipped cell and vs the real final-25 base list (three seeds). Also
checks the shipped arm against the an_hedge_b_warm dump's truth ranks on the rows they share.
"""
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def m25(r):
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0.0)


def boot(a, b, seed, n=4000):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return dict(d=float(a.mean() - b.mean()), lo=float(np.quantile(d, .025)),
                hi=float(np.quantile(d, .975)), p_le0=float((d <= 0).mean()))


d = json.loads((W / "an_stack_sim.json").read_text(encoding="utf-8"))
rows = [r for r in d["rows"] if r.get("error", "") == ""]
print("rows", len(rows), "of", len(d["rows"]))
for c in ("base_rank", "ship", "pick5", "hedge", "stack"):
    v = m25([r[c] for r in rows])
    print(f"  {c:10s} MRR@25 {v.mean():.5f}  top1 {np.mean([r[c] == 1 for r in rows]):.4f}")

out = dict(n=len(rows), metrics={c: float(m25([r[c] for r in rows]).mean())
                                for c in ("base_rank", "ship", "pick5", "hedge", "stack")}, boot={})
for arm in ("pick5", "hedge", "stack"):
    for base in ("ship", "base_rank"):
        a, b = m25([r[arm] for r in rows]), m25([r[base] for r in rows])
        out["boot"][f"{arm}_vs_{base}"] = {str(s): boot(a, b, s) for s in (0, 20261203, 7)}
for r in rows:
    r["ship_v"] = float(m25([r["ship"]])[0])
out["fired"] = dict(hedge=int(sum(r["hedge"] != r["ship"] for r in rows)),
                    stack=int(sum(r["stack"] != r["pick5"] for r in rows)))
out["wins_losses"] = {}
for arm, base in (("pick5", "ship"), ("hedge", "ship"), ("stack", "pick5"), ("ship", "base_rank")):
    out["wins_losses"][f"{arm}_vs_{base}"] = dict(
        wins=int(sum(r[arm] < r[base] for r in rows)),
        losses=int(sum(r[arm] > r[base] for r in rows)),
        ties=int(sum(r[arm] == r[base] for r in rows)))

# cross-check against the dump on shared mids (shipped truth rank must match)
dump = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
dmap = {str(r["key"]): int(r["truth_rank"]) for r in dump["rows"]
        if r.get("status", "ok") == "ok"}
shared = [r for r in rows if r["mid"] in dmap]
mis = [r for r in shared if int(r["ship"]) != dmap[r["mid"]]]
print("\ndump shared", len(shared), "shipped mismatches", len(mis),
      "dump shipped MRR", m25([dmap[r["mid"]] for r in shared]).mean())
out["dump_check"] = dict(shared=len(shared), mismatches=len(mis),
                         dump_mrr25=float(m25([dmap[r["mid"]] for r in shared]).mean()))

print("\npaired bootstrap (seed 20261203)")
for k, v in out["boot"].items():
    b = v["20261203"]
    print(f"  {k:22s} d {b['d']:+.5f} [{b['lo']:+.5f},{b['hi']:+.5f}] p<=0 {b['p_le0']:.3f}")
print(" wins/losses", json.dumps(out["wins_losses"]))
(W / "an_stack_sim_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("saved", W / "an_stack_sim_stats.json")
