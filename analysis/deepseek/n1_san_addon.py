"""Combined r2x additions over r2b, with its own 2000-draw control."""
import json
from pathlib import Path
import numpy as np
import n1_leakfree as n

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
c41 = n.load_c41()
Q, _ = n.load_lists(c41, "san")
n.prepare_votes(Q, c41)
nonweak = lambda d: d["has_mh"] and not d["weak"] and len(d["S"]) >= 2
weak = lambda d: d["has_mh"] and d["weak"] and len(d["S"]) >= 2
either = lambda d: d["has_mh"] and len(d["S"]) >= 2
valid = lambda d: d["rank2_valid"] and d["fused_margin"] > 0
d3, _ = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 3, 30, nonweak)
w, _ = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, weak)
add = sorted(d3 + w, key=lambda d: (not d["weak"], -d["fused_margin"], -d["agreed_margin"], d["qk"]))
r = n.price("r2x additions over r2b", Q, n.make_move_fires(add), [d for d in Q if either(d)],
            np.random.default_rng(n.SEED), "sanpier proxy; incremental to r2b")
(W / "n1_san_addon.json").write_text(json.dumps(r, indent=1), encoding="utf8")
print(json.dumps({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "units", "half0", "half1",
                                     "jitter_mean", "jitter_p95", "jitter_p_ge")}, indent=1))
