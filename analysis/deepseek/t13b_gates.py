"""Blind-region candidate tables + gate variants (fused>0 for arm a, etc.)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as n  # noqa: E402
import t13b_price as p  # noqa: E402


def main():
    c41 = n.load_c41()
    rng = np.random.default_rng(n.SEED + 3)
    for mode in ("nnpop", "san", "nnonly"):
        Q = pickle.load(open(W / f"t13b_Q_{mode}.pkl", "rb"))
        rows = [(d, *p.cand_table(c41, d)) for d in Q]
        blind = [d for d in Q if not d["has_mh"]]
        print(f"\n===== {mode}  blind lists {len(blind)}")
        for d, c, info in rows:
            if d["has_mh"]:
                continue
            tr = d["keys"][d["t"] - 1] if d["t"] else None
            print(f"  {d['qk']} t={d['t']} lead={d['S'][0][:14]}")
            for x in c:
                is_t = (x["smi"] == tr)
                print(f"    r{x['rank']:2d} agreed {x['agreed']:+.3f} fused {x['fused']:+.3f} "
                      f"cpv11 {x['cpv11']:+.3f} zpd {x['zpd']:+.2f}{'  <-- TRUTH' if is_t else ''}")
        # gate variants on the blind region
        for gname, pred in (
            ("base", lambda x: True),
            ("fused>0", lambda x: x["fused"] > 0),
            ("cpv11>0", lambda x: x["cpv11"] > 0),
            ("agreed>=0.25", lambda x: x["agreed"] >= 0.25),
            ("agreed<=0.75", lambda x: x["agreed"] <= 0.75),
        ):
            sub = [(d, [x for x in c if pred(x)], info) for d, c, info in rows if not d["has_mh"]]
            fires, fired = p.fires_rule(sub, "agreed", "agreed")
            r = n.price(f"{mode}:blind:{gname}", Q, fires, blind, rng, gname)
            print(f"  gate {gname:14s} fires {r['fires']:2d} {r['fix']}/{r['hurt']}/{r['neutral']} "
                  f"units {r['units']:+.3f} halves {r['half0']:+.3f}/{r['half1']:+.3f} "
                  f"jit {r['jitter_p95']:+.3f} p {r['jitter_p_ge']:.3f}")


if __name__ == "__main__":
    main()
