"""AN-XMODEL eyeball: print the loss rows and a few win rows of the protocol arm (e1_ins2)."""
import json
from pathlib import Path

W = Path(__file__).parent / "work"
ROWS = {r["mid"]: r for r in json.loads((W / "an_xmodel_bench.json").read_text(encoding="utf-8"))["rows"]}


def rr(x):
    return 1.0 / x if x > 0 else 0.0


def show(mid, why):
    r = ROWS[mid]
    ship = r["ship"]
    pick = r["picks"]["e1"]
    p = ship.index(pick["smiles"]) + 1
    new = [s for s in ship if s != pick["smiles"]]
    new.insert(1, pick["smiles"])
    nr = next((i for i, s in enumerate(new, 1) if r["truth_flags"][ship.index(s)]), 0)
    print(f"\n{why}: {mid} [{r['half']}]")
    print(f"  ship rank1 == e1 pick? {pick['smiles'] == ship[0]}; pick@{p} pick=truth={pick['is_truth']}")
    print(f"  truth: {r['truth_rank']} -> {nr}   (d={rr(nr)-rr(r['truth_rank']):+.4f})")
    print(f"  ship[0:6] = {ship[:6]}")
    print(f"  new [0:6] = {new[:6]}")


losses = []
wins = []
for mid, r in ROWS.items():
    pick = r["picks"]["e1"]
    if not pick or pick["smiles"] == r["ship"][0]:
        continue
    p = r["ship"].index(pick["smiles"]) + 1
    if p == 2:
        continue
    new = [s for s in r["ship"] if s != pick["smiles"]]
    new.insert(1, pick["smiles"])
    nr = next((i for i, s in enumerate(new, 1) if r["truth_flags"][r["ship"].index(s)]), 0)
    d = rr(nr) - rr(r["truth_rank"])
    (losses if d < 0 else wins if d > 0 else []).append((d, mid))

losses.sort()
for d, mid in losses:
    show(mid, f"LOSS d={d:+.4f}")
print()
for d, mid in sorted(wins, reverse=True)[:3]:
    show(mid, f"WIN  d={d:+.4f}")
