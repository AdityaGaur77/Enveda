"""AN-XMODEL step 3: arms + split-half protocol.

Arms (rank 1 never moves, except the shield1 DIAGNOSTIC which is reported but pre-declared
not-shippable): move family F's rank-1 pick to rank k in {2,3}, variant ins (remove+insert,
list stays 25) or swap (exchange with current rank k). Fired only when the pick exists, differs
from the shipped rank-1, and is not already at rank k. e2/pc are excluded from arms (their
disagreement picks are right 0.4% / 0.0% of the time - promoting them is measured-harmful).
Protocol: fit half (md5(mid) parity) chooses family x variant x rank by dMRR@25, ties break toward
swap over ins (an_hedge precedent), rank 2 over 3, e1 over gl (pre-registered primary); the frozen
pick is applied to the test half. Paired bootstrap 95% CI, 10,000 resamples, rng(0).
Also: hedge-overlap composition (h2swap tau .55/delta .5, both orders) and the shield1 mechanism row.
"""
import json
from pathlib import Path

import numpy as np

W = Path(__file__).parent / "work"
D = json.loads((W / "an_xmodel_bench.json").read_text(encoding="utf-8"))
ROWS = D["rows"]
NAMES = {"e1": "engine-1", "gl": "GLACIER"}


def rr(rank):
    return 1.0 / rank if rank > 0 else 0.0


def apply_arm(r, fam, variant, k):
    """Return the new list, or None if the arm does not fire. Rank 1 never moves."""
    ship = r["ship"]
    pick = r["picks"][fam]
    if not pick or pick["smiles"] == ship[0]:
        return None
    try:
        p = ship.index(pick["smiles"]) + 1     # 1-based current position; 0 = outside
    except ValueError:
        p = 0
    if p == k:
        return None
    if variant == "swap":
        if p < 1:                              # outside the list: swap is undefined
            return None
        out = list(ship)
        out[k - 1], out[p - 1] = out[p - 1], out[k - 1]
        return out
    out = [s for s in ship if s != pick["smiles"]]
    out.insert(k - 1, pick["smiles"])
    return out[:25]


def apply_shield(r):
    ship = r["ship"]
    pick = r["picks"]["e1"]
    if not pick or pick["smiles"] == ship[0]:
        return None
    p = ship.index(pick["smiles"])
    out = list(ship)
    out[0], out[p] = out[p], out[0]
    return out


def new_rank(r, new):
    if new is None:
        return r["truth_rank"]
    flags = r["truth_flags"]
    # order-preserving map: find first truth-identity position in the new list
    for i, s in enumerate(new, 1):
        j = r["ship"].index(s) if s in r["ship"] else -1
        if j >= 0 and flags[j]:
            return i
    return 0


def deltas(arm_fn, rows):
    out = []
    for r in rows:
        new = arm_fn(r)
        out.append(rr(new_rank(r, new)) - rr(r["truth_rank"]) if new is not None else 0.0)
    return np.asarray(out)


def ci(d, rows):
    rng = np.random.default_rng(0)
    n = len(d)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(10000, n))
    boots = d[idx].mean(axis=1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def report(label, d, rows, fired_n):
    lo, hi = ci(d, rows)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    print(f"  {label:22s} fired={fired_n:3d} W/L/T={wins}/{losses}/{len(rows)-wins-losses} "
          f"dMRR={d.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]")
    return dict(fired=fired_n, wins=wins, losses=losses, delta=float(d.mean()),
                lo=float(lo), hi=float(hi))


print(f"bench n={len(ROWS)}  ship MRR@25={np.mean([rr(r['truth_rank']) for r in ROWS]):.5f}")
fit = [r for r in ROWS if r["half"] == "fit"]
test = [r for r in ROWS if r["half"] == "test"]

# ---- per-arm table (descriptive on all halves; the PROTOCOL pick is chosen on fit only) ----
print("\nper-arm, per-half:")
results = {}
for fam in ("e1", "gl"):
    for variant in ("swap", "ins"):
        for k in (2, 3):
            fn = lambda r, f=fam, v=variant, kk=k: apply_arm(r, f, v, kk)
            fired = sum(1 for r in ROWS if fn(r) is not None)
            key = f"{fam}_{variant}{k}"
            results[key] = {h: report(f"{key} [{h}]", deltas(fn, rs), rs,
                                      sum(1 for r in rs if fn(r) is not None))
                            for h, rs in (("fit", fit), ("test", test), ("full", ROWS))}

# ---- protocol: fit half chooses, frozen to test ----
order = {k: i for i, k in enumerate(("e1", "gl"))}          # e1 pre-registered primary
vorder = {"swap": 0, "ins": 1}                              # swap preferred (an_hedge)
korder = {2: 0, 3: 1}
def _key_parts(key):
    fam, rest = key.split("_", 1)
    variant = "swap" if rest.startswith("swap") else "ins"
    return fam, variant, int(rest[len(variant):])


pick = min(results, key=lambda key: (-results[key]["fit"]["delta"], order[_key_parts(key)[0]],
                                     vorder[_key_parts(key)[1]], korder[_key_parts(key)[2]]))
print(f"\nPROTOCOL pick (fit half): {pick}  "
      f"fit dMRR {results[pick]['fit']['delta']:+.5f}  test {results[pick]['test']['delta']:+.5f} "
      f"[{results[pick]['test']['lo']:+.5f}, {results[pick]['test']['hi']:+.5f}]")

# ---- shield1 diagnostic (not shippable; reported as mechanism context) ----
print("\nshield1 diagnostic (move e1 pick to rank 1; NOT an arm):")
fired = sum(1 for r in ROWS if apply_shield(r) is not None)
d_shield = deltas(apply_shield, ROWS)
report("shield1 [full]", d_shield, ROWS, fired)
print(f"  top1 ship={np.mean([r['truth_rank']==1 for r in ROWS]):.4f} -> "
      f"{np.mean([(new_rank(r, apply_shield(r)) if apply_shield(r) else r['truth_rank'])==1 for r in ROWS]):.4f}")

# ---- hedge composition ----
print("\nhedge composition (h2swap tau=.55 delta=.5 on the base list):")
import sys
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return _gen.GetFingerprint(m)


def hedge_swap(lst):
    if len(lst) < 3:
        return None
    f0, f1 = fp(lst[0]), fp(lst[1])
    if f0 is None or f1 is None or DataStructs.TanimotoSimilarity(f0, f1) < 0.55:
        return None
    for j in range(2, min(10, len(lst))):
        fj = fp(lst[j])
        if fj is not None and DataStructs.TanimotoSimilarity(f0, fj) < 0.5:
            out = list(lst)
            out[1], out[j] = out[j], out[1]
            return out
    return None


def pick_smiles(r):
    return r["picks"]["e1"]["smiles"]


def arm_on_list(r, lst, fam="e1", variant="swap", k=2):
    """Apply the arm to an arbitrary list version of this molecule."""
    fake = dict(r)
    fake["ship"] = lst
    return apply_arm(fake, fam, variant, k)


for name, fn in (
        ("hedge only", lambda r: hedge_swap(r["ship"])),
        (f"{pick} then hedge", lambda r: hedge_swap(arm_on_list(r, r["ship"]) or r["ship"])),
        (f"hedge then {pick}", lambda r: (lambda h: arm_on_list(r, h) if h else None)(hedge_swap(r["ship"]))),
):
    d = []
    firedn = 0
    for r in ROWS:
        new = fn(r)
        firedn += int(new is not None)
        d.append(rr(new_rank(r, new)) - rr(r["truth_rank"]) if new is not None else 0.0)
    report(name + " [full]", np.asarray(d), ROWS, firedn)

# ---- anatomy of the protocol arm on fired rows ----
print(f"\nanatomy of {pick} on fired rows:")
fam, variant, k = _key_parts(pick)
recs = []
for r in ROWS:
    new = apply_arm(r, fam, variant, k)
    if new is None:
        continue
    p = r["ship"].index(r["picks"][fam]["smiles"]) + 1
    pick_t = int(r["picks"][fam]["is_truth"])
    d = rr(new_rank(r, new)) - rr(r["truth_rank"])
    recs.append((r["mid"], r["half"], p, pick_t, r["truth_rank"], new_rank(r, new), d))
import collections
by_pos = collections.Counter((x[2], x[3]) for x in recs)
print("  (pick position, pick=truth) -> n:", dict(sorted(by_pos.items())))
wins = [x for x in recs if x[6] > 1e-12]
losses = [x for x in recs if x[6] < -1e-12]
print(f"  wins: {len(wins)}  sum d={sum(x[6] for x in wins):+.4f}")
print(f"  losses: {len(losses)}  sum d={sum(x[6] for x in losses):+.4f}")
for x in losses:
    print(f"    loss row mid={x[0]} half={x[1]} pick@{x[2]} pick=truth={x[3]} truth {x[4]}->{x[5]} d={x[6]:+.4f}")
print(f"  fired rate: {len(recs)}/{len(ROWS)} = {len(recs)/len(ROWS):.3f}")
json.dump({k_: v_ for k_, v_ in results.items()},
          open(W / "an_xmodel_arms.json", "w"), indent=1)
print("saved", W / "an_xmodel_arms.json")
