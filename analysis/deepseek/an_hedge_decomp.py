"""AN-HEDGE step 3: decompose the hedge effect on instrument B.

(i)  fired-row win/loss decomposition for h2swap at the fitted gate,
(ii) tau-profile (plateau check) at delta=0.5 and delta=0.6, full bench, paired bootstrap CI,
(iii) contribution concentration (per-molecule delta),
(iv) same decomposition restricted to the test half.
"""
import json, sys
from pathlib import Path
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

def one(m, name, tau, delta):
    order = E.apply_arm(m, name, tau, delta)
    ship = m["truth"]
    if order is None:
        return ship, ship, False
    if m["truth_id"] in m["ids"]:
        pos = order.index(m["ids"].index(m["truth_id"])) + 1
    else:
        pos = 0
    return ship, pos, True

def mrr(r):
    r = np.asarray(r, float)
    return float(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0).mean())

def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float); b = np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    dd = (a[idx] - b[idx]).mean(1)
    return float(np.quantile(dd, 0.025)), float(np.quantile(dd, 0.975))

print("== (ii) tau profile, h2swap, full bench (n=%d) ==" % len(elig))
for delta in (0.5, 0.6):
    print(" delta", delta)
    for tau in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        fired = [one(m, "h2swap", tau, delta) for m in elig]
        nf = sum(1 for _, _, f in fired if f)
        va = [1 / p if 1 <= p <= 25 else 0 for _, p, _ in fired]
        vb = [1 / s if 1 <= s <= 25 else 0 for s, _, _ in fired]
        lo, hi = boot(va, vb, seed=3)
        print(f"  tau={tau:.2f} fired={nf:3d} d={mrr(va)-mrr(vb):+.5f} CI[{lo:+.5f},{hi:+.5f}]")

print("\n== (i) fired-row decomposition, h2swap tau=0.55 delta=0.5 ==")
for label, sel in (("full", elig), ("test", [m for m in elig if m["half"] == "test"]),
                   ("fit", [m for m in elig if m["half"] == "fit"])):
    w2 = l2 = w3 = l3 = other = 0.0
    wins = losses = 0
    for m in sel:
        s, p, f = one(m, "h2swap", 0.55, 0.5)
        if not f:
            continue
        dd = (1 / p if 1 <= p <= 25 else 0) - (1 / s if 1 <= s <= 25 else 0)
        if dd > 1e-9:
            wins += 1
        elif dd < -1e-9:
            losses += 1
        # classify by ship/arm rank-2 state
        if m["truth_id"] in m["ids"]:
            tid = m["ids"].index(m["truth_id"])
        else:
            tid = -1
        ship2 = (tid == 1)
        arm2 = False
        if f:
            order = E.apply_arm(m, "h2swap", 0.55, 0.5)
            arm2 = (tid >= 0 and order.index(tid) == 1)
        if arm2 and not ship2:
            w2 += dd
        elif ship2 and not arm2:
            l2 += dd
        elif (not ship2) and (not arm2):
            other += dd
    print(f" {label}: fired_wins={wins} fired_losses={losses} "
          f"sum_d_rank2_gain={w2:+.3f} sum_d_rank2_loss={l2:+.3f} sum_d_other={other:+.3f}")

print("\n== (iii) per-molecule delta concentration (full, fired only) ==")
ds = []
for m in elig:
    s, p, f = one(m, "h2swap", 0.55, 0.5)
    if f:
        dd = (1 / p if 1 <= p <= 25 else 0) - (1 / s if 1 <= s <= 25 else 0)
        ds.append((dd, m["key"], s, p))
ds.sort(reverse=True)
top = [x for x in ds if x[0] > 0]
print("fired", len(ds), "winners", len(top), "losers", len(ds) - len(top))
print("sum", round(sum(x[0] for x in ds), 4), "top5", [(x[1], x[2], x[3], round(x[0], 3)) for x in ds[:5]])
print("bottom5", [(x[1], x[2], x[3], round(x[0], 3)) for x in ds[-5:]])
print("mean fired d", round(sum(x[0] for x in ds) / len(ds), 5))

print("\n== fired rows: was rank-2 a metric twin of a correct rank-1? ==")
tw = 0
for m in elig:
    s, p, f = one(m, "h2swap", 0.55, 0.5)
    if f and m["truth"] == 1 and p != 1:
        # r1 correct and the swap changed the truth's rank -> r2 was also metric-true
        tw += 1
print("fired rows with r1 correct and truth moved:", tw)
