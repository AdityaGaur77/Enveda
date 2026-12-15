"""AN-VETO step 5: final checks quoted in the report."""
import json
from pathlib import Path

import numpy as np

import an_veto_eval as ev

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def main():
    B = ev.load("an_veto_b_warm.json")
    Aw = ev.load("an_veto_a_warm.json")
    Ac = ev.load("an_veto_a_cold.json")

    # 1. any gate with a B win?
    best_b = None
    pos_fit = 0
    maxfit = -9
    nb_win = 0
    for g in ev.gates():
        e = ev.evalpop(B, g)
        if e["w"] > 0:
            nb_win += 1
            if best_b is None or e["w"] - e["l"] > best_b[0]:
                best_b = (e["w"] - e["l"], g, e)
        r = ev.proj(g, B, Aw, Ac, "fit")
        maxfit = max(maxfit, r["dB"])
        if r["dB"] > 0:
            pos_fit += 1
    print("gates with >=1 B win:", nb_win)
    print("best B gate by wins-losses:", best_b)
    print("max fit dB:", round(maxfit, 5), " gates with positive fit dB:", pos_fit)

    # 2. the literal gate's B casualty
    g = (0.90, 0.90, 2.0, -9.0, 1)
    for p in B:
        if ev.fires(p, g):
            print("literal gate B fire:", {k: p[k] for k in
                  ("key", "base", "truth_c", "score", "b1", "z1", "a_mc", "a_tan", "nanc")})
    for nm, pop in (("Aw", Aw), ("Ac", Ac)):
        f = [p for p in pop if ev.fires(p, g)]
        print(f"literal gate {nm} fires:", [(p["key"], p["base"], p["truth_c"],
                                             round(p["a_mc"], 3), round(p["a_tan"], 3)) for p in f])

    # 3. the always-override rank-1 arithmetic
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        w = sum(1 for p in pop if p["base"] == 1 and not p["truth_c"])
        win = sum(1 for p in pop if p["truth_c"] and p["base"] != 1)
        print(f"always override {nm}: rank1 W {win} / L {w} / n {len(pop)}")

    # 4. candidate truth counts per scenario
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        print(nm, "cand truth", sum(p["truth_c"] for p in pop), "/", len(pop))

    # 5. fire rate of the pooled gate vs base-list regime
    g2 = (0.0, 0.0, 4.0, -9.0, 1)
    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        print("pooled gate", nm, "fire", np.mean([ev.fires(p, g2) for p in pop]))

    # 6. a_tan of candidate-truth vs others
    for nm, pop in (("B", B), ("Ac", Ac)):
        t = [p["a_tan"] for p in pop if p["truth_c"]]
        n = [p["a_tan"] for p in pop if not p["truth_c"]]
        print(nm, "truth a_tan median", round(float(np.median(t)), 3) if t else None,
              "non-truth", round(float(np.median(n)), 3))


if __name__ == "__main__":
    main()
