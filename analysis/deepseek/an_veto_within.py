"""AN-VETO sensitivity: the within-list reading -- promote the analog vote's top *base* row
(ranks 2-25) to rank 1, no membership change. Also measured because the task's 'no inserts at
all' can be read that way. A pure reorder cannot touch absent truths, so the board's 0.388
absent bucket contributes exactly 0 by construction.

Run: py -3.14 -X utf8 analysis/deepseek/an_veto_within.py
"""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
SHIP, S25, S625 = 0.440, 0.0846, 0.0331

MC = (0.0, 0.85, 0.90, 0.95)
TAN = (0.0, 0.80, 0.90, 0.95)
Z = (0.0, 1.0, 2.0, 3.0)
MARG = (-9.0, 0.05, 0.10, 0.20)


def half(key):
    return "fit" if int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2 == 0 else "test"


def prep(r):
    bs = r["base_score"]
    r_base = int(r["truth_rank_base"])
    cand = None
    for k in range(1, min(25, len(bs))):
        if bs[k] is None:
            continue
        if cand is None or bs[k] > bs[cand]:
            cand = k
    if cand is None:
        return None
    bs_f = [x for x in bs if x is not None]
    b1 = bs[0] if bs[0] is not None else None
    sd = float(np.std(bs_f)) if len(bs_f) > 1 and np.std(bs_f) > 1e-9 else 1.0
    score = float(bs[cand])
    if r_base == cand + 1:
        rn = 1
    elif r_base == 0:
        rn = 0
    elif r_base < cand + 1:
        rn = r_base + 1
    else:
        rn = r_base
    v0 = 1 / r_base if 1 <= r_base <= 25 else 0.0
    v1 = 1 / rn if 1 <= rn <= 25 else 0.0
    return dict(key=str(r["key"]), half=half(r["key"]), base=r_base, k=cand + 1,
                win=(r_base == cand + 1), loss=(r_base == 1), truth_c=(r_base == cand + 1),
                d=v1 - v0, a_mc=r["base_a_mc"][cand], a_tan=r["base_a_tan"][cand],
                tan_top1=r["base_tan_top1"][cand], nanc=int(r["n_anchor"]),
                z1=(score - b1) / sd if b1 is not None else -99.0,
                marg=(score - b1) if b1 is not None else -99.0)


def load(name):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    out = []
    for r in d["rows"]:
        p = prep(r)
        if p is not None:
            out.append(p)
    return out


def fires(p, g):
    mc, tan, zmin, marg = g
    return p["a_mc"] >= mc and p["a_tan"] >= tan and p["z1"] >= zmin and p["marg"] >= marg


def wB(pop):
    n1 = sum(1 for p in pop if p["base"] == 1)
    n25 = sum(1 for p in pop if 2 <= p["base"] <= 5)
    n625 = sum(1 for p in pop if 6 <= p["base"] <= 25)
    w = np.zeros(len(pop))
    for i, p in enumerate(pop):
        if p["base"] == 1 and n1:
            w[i] = SHIP / n1
        elif 2 <= p["base"] <= 5 and n25:
            w[i] = S25 / n25
        elif 6 <= p["base"] <= 25 and n625:
            w[i] = S625 / n625
    return w


def ep(pop, g):
    f = [p for p in pop if fires(p, g)]
    return dict(fired=len(f), w=sum(p["win"] for p in f), l=sum(p["loss"] for p in f),
                d=float(np.mean([p["d"] for p in f])) if f else 0.0)


def main():
    B, Aw, Ac = (load("an_veto_b_warm.json"), load("an_veto_a_warm.json"),
                 load("an_veto_a_cold.json"))
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        print(nm, len(pop), "top-voted base row is truth",
              round(np.mean([p["win"] for p in pop]), 3), "base1 truth",
              round(np.mean([p["loss"] for p in pop]), 3))
    print("\n=== named gate variants (within-list) ===")
    for g in [(0.90, 0.90, 2.0, -9.0), (0.0, 0.90, 2.0, -9.0), (0.0, 0.0, 2.0, -9.0),
              (0.0, 0.0, 3.0, -9.0)]:
        s = f"mc>={g[0]:.2f} tan>={g[1]:.2f} z1>={g[2]:.1f}"
        parts = []
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            e = ep(pop, g)
            parts.append(f"{nm} {e['fired']}({e['w']}W/{e['l']}L,d{e['d']:+.3f})")
        w = wB(B)
        dB = float(np.sum(w * np.array([p["d"] if fires(p, g) else 0.0 for p in B])))
        print(f"{s:32s} " + "  ".join(parts) + f"  dB {dB:+.4f}")

    print("\n=== fit on B fit half, test on B test half (present only) ===")
    best = None
    for g in itertools.product(MC, TAN, Z, MARG):
        Bs = [p for p in B if p["half"] == "fit"]
        w = wB(Bs)
        dB = float(np.sum(w * np.array([p["d"] if fires(p, g) else 0.0 for p in Bs])))
        nf = ep(Bs, g)["fired"]
        cand = (-round(dB, 6), nf, g)
        if best is None or cand < best[0]:
            best = (cand, g, dB)
    g, dBfit = best[1], best[2]
    Bt = [p for p in B if p["half"] == "test"]
    wt = wB(Bt)
    dBtest = float(np.sum(wt * np.array([p["d"] if fires(p, g) else 0.0 for p in Bt])))
    print("fit gate", g, "fit dB", round(dBfit, 5), "test dB", round(dBtest, 5),
          "test fired/W/L", ep(Bt, g))
    # oracle
    wo = wB(B)
    dbor = float(np.sum(wo * np.array([p["d"] if p["win"] else 0.0 for p in B])))
    print("present-only oracle dB", round(dbor, 5))


if __name__ == "__main__":
    main()
