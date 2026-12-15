"""AN-STACKAUDIT: independent re-run of both headline numbers.

HEDGE: rebuild the 307 dumped SIM lists, re-evaluate h2swap at the *frozen* gate (tau .55,
delta .50) with three bootstrap seeds, then re-select the gate on an ALTERNATE md5 split salt
(the split is the only fitted choice the test number inherits) and re-evaluate.

PICK5: take the per-molecule ranks stored by an_full_bench (an_full_warm/cold.json) and recompute
the paired bootstrap for ins_full1 and ins_1_pool25 vs shipped_cos4 with two new seeds.

Reads only analysis/deepseek/work; writes only analysis/deepseek/work/an_stack_rerun.json.
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def half(key, salt=""):
    return int(hashlib.md5((str(key) + salt).encode()).hexdigest(), 16) % 2


def mrr25(ranks):
    r = np.asarray(ranks, float)
    return float(np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0).mean())


def boot(a, b, seed, n=4000):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return dict(d=float(a.mean() - b.mean()), lo=float(np.quantile(d, .025)),
                hi=float(np.quantile(d, .975)), p_le0=float((d <= 0).mean()))


# ---------------------------------------------------------------- HEDGE
import sys
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import an_hedge_eval as he  # noqa: E402


def hedge_rows():
    d = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
    rows = [r for r in d["rows"] if r.get("status", "ok") == "ok"]
    pool = set()
    for r in rows:
        pool.update(str(x) for x in r["merged25"])
    F = he.fps(sorted(pool))
    out = []
    for r in rows:
        ids = [str(x) for x in r["ids25"]]
        tsmi = [str(x) for x in r["merged25"]]
        tans = {}
        for i in range(min(12, len(tsmi))):
            for j in range(i + 1, min(12, len(tsmi))):
                v = he.tan(F.get(tsmi[i]), F.get(tsmi[j]))
                if v is not None:
                    tans[(i, j)] = v
        out.append(dict(key=str(r["key"]), ids=ids, kinds=r["kinds"], tans=tans,
                        truth_id=r.get("truth_id"), truth=int(r["truth_rank"]),
                        n_new=int(r["n_new"])))
    return out


def hedge_arm_rank(m, tau, delta):
    order = he.apply_arm(m, "h2swap", tau, delta)
    if order is None:
        return m["truth"]
    return order.index(m["ids"].index(m["truth_id"])) + 1 if m["truth_id"] in m["ids"] else 0


def pick_gate(rows):
    best = None
    base = mrr25([m["truth"] for m in rows])
    for tau, delta in itertools.product(he.TAUS, he.DELTAS):
        dv = mrr25([hedge_arm_rank(m, tau, delta) for m in rows]) - base
        cand = (-round(dv, 6), -tau, delta)
        if best is None or cand < best[0]:
            best = (cand, tau, delta, dv)
    return dict(tau=best[1], delta=best[2], d_fit=round(best[3], 5))


def evaluate(rows, tau, delta, tag, seeds):
    ship = [m["truth"] for m in rows]
    arm = [hedge_arm_rank(m, tau, delta) for m in rows]
    va = [1 / x if 1 <= x <= 25 else 0 for x in arm]
    vb = [1 / x if 1 <= x <= 25 else 0 for x in ship]
    res = dict(tag=tag, n=len(rows), fired=sum(1 for m in rows
                                               if he.apply_arm(m, "h2swap", tau, delta) is not None),
               mrr_ship=round(mrr25(ship), 5), mrr_arm=round(mrr25(arm), 5),
               wins=sum(1 for s, a in zip(ship, arm) if a < s),
               losses=sum(1 for s, a in zip(ship, arm) if a > s))
    res["boot"] = {str(s): boot(va, vb, s) for s in seeds}
    return res


mols = hedge_rows()
for m in mols:
    m["half0"] = half(m["key"], "")
    m["half1"] = half(m["key"], "|an_stack_audit_v1")

hedge = dict(n=len(mols), shipped_mrr25=round(mrr25([m["truth"] for m in mols]), 5))

# frozen gate, same split (md5 parity) -> three bootstrap seeds
elig = [m for m in mols if m["n_new"] >= 1 and len(m["ids"]) >= 2]
test0 = [m for m in elig if m["half0"] == 1]
fit0 = [m for m in elig if m["half0"] == 0]
hedge["frozen_gate_same_split"] = evaluate(test0, .55, .50, "test", (0, 20261203, 7))
hedge["full_same_split"] = evaluate(elig, .55, .50, "full", (0, 20261203, 7))
hedge["split0_sizes"] = dict(fit=len(fit0), test=len(test0))

# alternate split salt: re-select the gate on the new fit half, evaluate on the new test half
fit1 = [m for m in elig if m["half1"] == 0]
test1 = [m for m in elig if m["half1"] == 1]
gate1 = pick_gate(fit1)
hedge["alt_split"] = dict(gate=gate1, sizes=dict(fit=len(fit1), test=len(test1)),
                          fit=evaluate(fit1, gate1["tau"], gate1["delta"], "fit", (0,)),
                          test=evaluate(test1, gate1["tau"], gate1["delta"], "test", (0, 20261203, 7)),
                          full=evaluate(elig, gate1["tau"], gate1["delta"], "full", (0, 20261203, 7)))
# same alternate split, frozen shipped gate (does the test number survive a different half?)
hedge["alt_split_frozen"] = evaluate(test1, .55, .50, "test", (0, 20261203, 7))

# ---------------------------------------------------------------- PICK5
pick = {}
for name in ("an_full_warm.json", "an_full_cold.json"):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    import pandas as pd
    df = pd.DataFrame(d["rows"])
    rec = dict(n=len(df))
    for arm in ("ins_full1", "ins_1_pool25", "ins_1_pool250", "ins_full4"):
        r = df[arm].astype(float).fillna(1e6).values
        b = df["shipped_cos4"].astype(float).fillna(1e6).values
        ma = np.where(r <= 25, 1 / np.maximum(r, 1), 0.0)
        mb = np.where(b <= 25, 1 / np.maximum(b, 1), 0.0)
        m5a = np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)
        m5b = np.where(b <= 5, 1 / (2 * np.maximum(b, 1)), 0.0)
        rec[arm] = dict(mrr25=round(float(ma.mean()), 5), delta25=round(float(ma.mean() - mb.mean()), 5),
                        delta5=round(float(m5a.mean() - m5b.mean()), 5),
                        boot25={str(s): boot(ma, mb, s) for s in (11, 20261203, 7)},
                        boot5={str(s): boot(m5a, m5b, s) for s in (20261203,)})
    pick[name] = rec

out = dict(hedge=hedge, pick5=pick)
(W / "an_stack_rerun.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

print("HEDGE n", hedge["n"], "shipped", hedge["shipped_mrr25"])
print(" frozen gate same split:", json.dumps(hedge["frozen_gate_same_split"]))
print(" full:", json.dumps(hedge["full_same_split"]))
print(" alt split gate:", json.dumps(hedge["alt_split"]["gate"]), hedge["alt_split"]["sizes"])
print("  alt test:", json.dumps(hedge["alt_split"]["test"]))
print("  alt test frozen gate:", json.dumps(hedge["alt_split_frozen"]))
for name, rec in pick.items():
    print("PICK5", name, "n", rec["n"])
    for arm in ("ins_full1", "ins_1_pool25", "ins_1_pool250"):
        print(" ", arm, "d25", rec[arm]["delta25"], "d5", rec[arm]["delta5"],
              "boot25", json.dumps(rec[arm]["boot25"]["20261203"]))
print("saved", W / "an_stack_rerun.json")
