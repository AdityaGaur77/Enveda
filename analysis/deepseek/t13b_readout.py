"""Compact readout of work/t13b_price.json: exact-blind (ICE/GL uncovered top-25), mhproxy, leverage."""
import json
from pathlib import Path

W = Path(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work")
J = json.loads((W / "t13b_price.json").read_text(encoding="utf8"))
print("meta", J["meta"])
for mode, block in J["modes"].items():
    print(f"\n===== {mode}")
    for rname in ("molblind", "mhproxy"):
        b = block[rname]
        print(f"-- {rname}: lists {b['lists']} eligible {b['eligible']} multi {len(b['multi'])} "
              f"truth@1 {len(b['truth1'])} present {len(b['truth_any'])} cands {b['cand_counts']}")
        for name, r in b["arms"].items():
            print(f"   {name:20s} fires {r['fires']:3d} {r['fix']}/{r['hurt']}/{r['neutral']} "
                  f"units {r['units']:+.3f} halves {r['half0']:+.3f}/{r['half1']:+.3f} "
                  f"jit {r['jitter_p95']:+.3f} p {r['jitter_p_ge']:.3f} ranks {r['move_ranks']}")
        base = b["arms"]["agreed|agreed"]
        print("   base fire rows:", [(x["qk"], x["rank"], round(x["delta"], 3), x["truth_rank"]) for x in base.get("fire_rows", [])])
        print("   leverage:", {k: (v["same_fires"], v["same_lists"], v["diff_lists"]) for k, v in b["leverage"].items()})
