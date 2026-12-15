"""AN-VETO step 4: the numbers the report quotes -- ceilings, weighted decomposition, CIs."""
import json
from pathlib import Path

import numpy as np

import an_veto_eval as ev

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def oracle_gate(pop):
    return [p for p in pop if p["truth_c"]]


def main():
    B = ev.load("an_veto_b_warm.json")
    Aw = ev.load("an_veto_a_warm.json")
    Ac = ev.load("an_veto_a_cold.json")

    for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
        f = oracle_gate(pop)
        # oracle per-row delta, weighted as the rule would be on the board
        if nm == "B":
            w = ev.wB(pop)
            d = np.array([p["d"] if p["truth_c"] else 0.0 for p in pop])
            print(f"oracle {nm}: rows {len(f)} weighted dB {np.sum(w * d):+.5f} "
                  f"(wins {sum(1 for p in f if p['base'] != 1)}, no-op {sum(1 for p in f if p['base']==1)})")
        else:
            absent = [p for p in pop if p["base"] == 0]
            da = np.mean([p["d"] if p["truth_c"] else 0.0 for p in absent])
            print(f"oracle {nm}: rows {len(f)} on {len(absent)} absent rows -> "
                  f"SABS*mean {0.388 * da:+.5f}")
    print()

    named = [(0.90, 0.90, 2.0, -9.0, 1), (0.0, 0.90, 4.0, -9.0, 1)]
    for g in named:
        print("gate", ev.fmt_gate(g))
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            e = ev.evalpop(pop, g)
            print(f"  {nm}: fired {e['fired']} W/L/T {e['w']}/{e['l']}/{e['t']} "
                  f"cond d {e['d']:+.4f} r1 {e['r1_before']:.2f}->{e['r1_after']:.2f}")
        r = ev.proj(g, B, Aw, Ac, None)
        print(f"  dB {r['dB']:+.5f}  warm_all {r['warm_all']:+.5f} cold_all {r['cold_all']:+.5f}  "
              f"board warm {r['board_warm']:+.5f} cold {r['board_cold']:+.5f}")
        for h in ("fit", "test"):
            rt = ev.proj(g, B, Aw, Ac, h)
            print(f"  {h}: dB {rt['dB']:+.5f} board cold {rt['board_cold']:+.5f}")
        bt, lo, hi = ev.boot_board(g, B, Aw, Ac, "test", "cold")
        print(f"  test boot cold {bt:+.5f} [{lo:+.5f},{hi:+.5f}]")
        print()

    # fire rate of the pooled gates (they are the only positive ones)
    for g in [(0.0, 0.0, 4.0, -9.0, 2), (0.0, 0.0, 4.0, -9.0, 1)]:
        print("pooled-style gate", ev.fmt_gate(g))
        for nm, pop in (("B", B), ("Aw", Aw), ("Ac", Ac)):
            e = ev.evalpop(pop, g)
            print(f"  {nm}: fired {e['fired']}/{len(pop)} prec {e['w']/max(e['fired'],1):.3f} "
                  f"W/L/T {e['w']}/{e['l']}/{e['t']}")
        for h in ("fit", "test"):
            rt = ev.proj(g, B, Aw, Ac, h)
            print(f"  {h}: dB {rt['dB']:+.5f} board warm {rt['board_warm']:+.5f} cold {rt['board_cold']:+.5f}")
        print()


if __name__ == "__main__":
    main()
