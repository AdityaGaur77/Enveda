"""AN-VETO: the literal top-anchor reading (top1 cosine >= 0.9 AND tan(row, top1 anchor) >= 0.9)."""
import numpy as np
import an_veto_eval as ev


def fires_lit(p, mc=0.90, tan=0.90, z=2.0):
    return p["top1"] >= mc and p["tan1"] >= tan and p["z1"] >= z


def main():
    B, Aw, Ac = (ev.load("an_veto_b_warm.json"), ev.load("an_veto_a_warm.json"),
                 ev.load("an_veto_a_cold.json"))
    for mc, tan, z in ((0.90, 0.90, 2.0), (0.90, 0.90, 0.0), (0.85, 0.85, 2.0)):
        print(f"literal gate top1>={mc} tan1>={tan} z1>={z}")
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            f = [p for p in pop if fires_lit(p, mc, tan, z)]
            w = sum(1 for p in f if p["truth_c"] and p["base"] != 1)
            l = sum(1 for p in f if p["base"] == 1 and not p["truth_c"])
            d = sum(p["d"] for p in f) / len(pop)
            print(f"  {nm}: fired {len(f)} W/L {w}/{l} mean d over pop {d:+.4f} "
                  f"rows {[(p['key'], p['base'], p['truth_c']) for p in f]}")
        # board
        w = ev.wB(B)
        dB = float(np.sum(w * np.array([p["d"] if fires_lit(p, mc, tan, z) else 0.0 for p in B])))
        da = np.mean([p["d"] if fires_lit(p, mc, tan, z) else 0.0 for p in Ac if p["base"] == 0])
        print(f"  dB {dB:+.5f} cold_all {da:+.5f} board_cold {dB + 0.388 * da:+.5f}")


main()
