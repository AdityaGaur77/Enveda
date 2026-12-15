"""Sensitivity: h2swap at (0.55, 0.5) vs (0.55, 0.6) and (0.60, 0.6) on fit/test halves."""
import json, sys
import numpy as np
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import an_hedge_eval as E

W = E.W
d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
rows = [r for r in d["rows"] if r["status"] == "ok"]
pool = sorted({str(x) for r in rows for x in r["merged25"]})
F = E.fps(pool)
mols = []
for r in rows:
    ids = [str(x) for x in r["ids25"]]
    tsmi = [str(x) for x in r["merged25"]]
    tans = {}
    for i in range(min(12, len(tsmi))):
        for j in range(i + 1, min(12, len(tsmi))):
            v = E.tan(F.get(tsmi[i]), F.get(tsmi[j]))
            if v is not None:
                tans[(i, j)] = v
    mols.append(dict(key=str(r["key"]), ids=ids, kinds=r["kinds"], tans=tans,
                     truth_id=r.get("truth_id"), truth=int(r["truth_rank"]), n_new=int(r["n_new"]),
                     half=E.half(str(r["key"])), tan12=tans.get((0, 1))))
elig = [m for m in mols if m["n_new"] >= 1 and len(m["ids"]) >= 2]

def one(m, tau, delta):
    order = E.apply_arm(m, "h2swap", tau, delta)
    if order is None:
        return m["truth"], False
    tid = m["ids"].index(m["truth_id"]) if m["truth_id"] in m["ids"] else -1
    return (order.index(tid) + 1 if tid >= 0 else 0), True

def mrr(rs):
    r = np.asarray(rs, float)
    return float(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0).mean())

def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float); b = np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    dd = (a[idx] - b[idx]).mean(1)
    return float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))

for tau, delta in ((0.55, 0.5), (0.55, 0.6), (0.60, 0.6), (0.50, 0.6)):
    out = {}
    for label, sel in (("fit", [m for m in elig if m["half"] == "fit"]),
                       ("test", [m for m in elig if m["half"] == "test"]),
                       ("full", elig)):
        pr = [one(m, tau, delta) for m in sel]
        vb = [1 / m["truth"] if 1 <= m["truth"] <= 25 else 0 for m in sel]
        va = [1 / p if 1 <= p <= 25 else 0 for (p, _) in pr]
        lo, hi = boot(va, vb, seed=5)
        wins = sum(1 for (p, f), b in zip(pr, vb)
                   if f and (1 / p if 1 <= p <= 25 else 0) > b)
        losses = sum(1 for (p, f), b in zip(pr, vb)
                     if f and (1 / p if 1 <= p <= 25 else 0) < b)
        fired = sum(1 for _, f in pr if f)
        out[label] = dict(d=round(mrr(va) - mrr(vb), 5), lo=round(lo, 5), hi=round(hi, 5),
                          fired=fired, wins=wins, losses=losses)
    print(f"h2swap tau={tau} delta={delta}: " + json.dumps(out))
