"""AN-VETO step 6: is any firing region favourable on the present bench? Joint rates."""
import json
from pathlib import Path

import numpy as np

import an_veto_eval as ev

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def main():
    B = ev.load("an_veto_b_warm.json")
    Ac = ev.load("an_veto_a_cold.json")
    for nm, pop in (("B", B), ("Ac", Ac)):
        print(f"\n{nm}: base1 score quintile x candidate truth / base1 truth")
        v = np.array([p["b1"] if p["b1"] is not None else -1 for p in pop])
        qs = np.quantile(v, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for i in range(5):
            s = [p for p in pop if qs[i] <= (p["b1"] if p["b1"] is not None else -1) <= qs[i + 1]]
            if not s:
                continue
            print(f"  b1 [{qs[i]:.3f},{qs[i+1]:.3f}] n={len(s):3d} "
                  f"P(cand truth)={np.mean([p['truth_c'] for p in s]):.3f} "
                  f"P(base1 truth)={np.mean([p['base']==1 for p in s]):.3f} "
                  f"P(base1 wrong & cand truth)={np.mean([p['truth_c'] and p['base']!=1 for p in s]):.3f}")

    # bound: expected present delta per fire if the gate were 'any row'
    print("\nB overall P(cand truth)", np.mean([p["truth_c"] for p in B]),
          "P(base1 truth)", np.mean([p["base"] == 1 for p in B]))
    print("best possible per-fire present delta if it fired only on cand-truth rows:",
          np.mean([p["d"] for p in B if p["truth_c"]]))
    print("worst: base1-truth rows", np.mean([p["d"] for p in B if p["base"] == 1]))

    # shipped 5-slot cost on B: base vs merged truth ranks from the hedge dump
    d = json.loads((W / "an_hedge_b_warm.json").read_text())
    rows = [r for r in d["rows"] if r.get("status") == "ok"]
    r = np.array([r["truth_rank"] for r in rows], float)
    print("B shipped-merge MRR@25", round(float(np.mean(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0))), 4))
    rb = np.array([p["base"] for p in B], float)
    print("B base MRR@25", round(float(np.mean(np.where((rb >= 1) & (rb <= 25), 1 / np.maximum(rb, 1), 0))), 4))


if __name__ == "__main__":
    main()
