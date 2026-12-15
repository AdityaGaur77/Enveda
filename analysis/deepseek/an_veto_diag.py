"""AN-VETO step 3: diagnostics -- is any measured feature a truth signal, and is there a
rare gate that does not lose on the present bench?

Run: py -3.14 -X utf8 analysis/deepseek/an_veto_diag.py
"""
import json
from pathlib import Path

import numpy as np

import an_veto_eval as ev

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def auc(x, y):
    """rank AUC of x for binary y (ties average)."""
    x = np.asarray(x, float)
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(1, len(x) + 1)
    # average ties
    vals, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    for k, c in enumerate(cnt):
        if c > 1:
            ranks[inv == k] = ranks[inv == k].mean()
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    B = ev.load("an_veto_b_warm.json")
    Aw = ev.load("an_veto_a_warm.json")
    Ac = ev.load("an_veto_a_cold.json")

    print("=== AUC of each feature for 'candidate is the truth' ===")
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        y = [p["truth_c"] for p in pop]
        print(f"{nm} (n={len(pop)}, pos={sum(y)})")
        for f in ("score", "a_mc", "a_tan", "tan1", "top1", "z1", "z", "marg", "nanc"):
            a = auc([p[f] for p in pop], y)
            print(f"  {f:6s} AUC {a:.3f}")

    print("\n=== P(base rank 1 correct) by the candidate's margin over base rank 1 (B) ===")
    for lo, hi in ((-9, 0), (0, 1), (1, 2), (2, 4), (4, 99)):
        s = [p for p in B if lo <= p["z1"] < hi]
        if not s:
            continue
        print(f"  z1 in [{lo},{hi}): n={len(s):3d} P(base1 ok)={np.mean([p['base']==1 for p in s]):.3f} "
              f"P(cand truth)={np.mean([p['truth_c'] for p in s]):.3f}")

    print("\n=== P(truth) by Tanimoto(candidate, argmax anchor), rows with candidate ===")
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        print(nm)
        for lo, hi in ((0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)):
            s = [p for p in pop if lo <= p["a_tan"] < hi]
            if not s:
                continue
            print(f"  tan[{lo:.1f},{hi:.2f}): n={len(s):3d} P(cand truth)={np.mean([p['truth_c'] for p in s]):.3f} "
                  f"P(base1 truth)={np.mean([p['base']==1 for p in s]):.3f}")

    print("\n=== oracle: fire exactly on candidate==truth rows ===")
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        f = [p for p in pop if p["truth_c"]]
        print(f"  {nm}: {len(f)} rows, sum d {sum(p['d'] for p in f):+.3f}, "
              f"rank1 wins {sum(1 for p in f if p['base']!=1)}, losses {sum(1 for p in f if p['base']==1)}")

    print("\n=== best gate under 'fire <= 5 on B and <= 2 losses on B' (full bench) ===")
    best = None
    for g in ev.gates():
        b = ev.evalpop(B, g)
        if b["fired"] > 5 or b["l"] > 2:
            continue
        r = ev.proj(g, B, Aw, Ac, None)
        # prefer cold-board, tie-break fewer B losses
        cand = (-round(r["board_cold"], 6), b["l"], g)
        if best is None or cand < best[0]:
            best = (cand, g, r, b)
    if best:
        _, g, r, b = best
        print("gate", ev.fmt_gate(g))
        print(f"  B fired {b['fired']} W/L/T {b['w']}/{b['l']}/{b['t']} dB {r['dB']:+.4f}")
        for nm, pop in (("Aw", Aw), ("Ac", Ac)):
            e = ev.evalpop(pop, g)
            print(f"  {nm} fired {e['fired']} W/L/T {e['w']}/{e['l']}/{e['t']} d {e['d']:+.4f}")
        print(f"  board warm {r['board_warm']:+.4f} cold {r['board_cold']:+.4f}")
        # test halves
        for h in ("fit", "test"):
            rt = ev.proj(g, B, Aw, Ac, h)
            bt = ev.evalpop(ev.sub(B, h), g)
            print(f"  {h}: B fired {bt['fired']} W/L/T {bt['w']}/{bt['l']}/{bt['t']} "
                  f"dB {rt['dB']:+.4f} board warm {rt['board_warm']:+.4f} cold {rt['board_cold']:+.4f}")

    print("\n=== cold: does any gate reach P(cand truth | fire) >= 0.5 with >=3 fires? ===")
    best2 = None
    for g in ev.gates():
        e = ev.evalpop(Ac, g)
        if e["fired"] < 3:
            continue
        prec = e["w"] / e["fired"] if e["fired"] else 0
        cand = (-prec, -e["fired"], g)
        if best2 is None or cand < best2[0]:
            best2 = (cand, g, e)
    if best2:
        _, g, e = best2
        print("gate", ev.fmt_gate(g), "cold fired", e["fired"], "wins", e["w"], "prec", round(e["w"]/e["fired"], 3))
        b = ev.evalpop(B, g)
        print(f"  B fired {b['fired']} W/L/T {b['w']}/{b['l']}/{b['t']}")


if __name__ == "__main__":
    main()
