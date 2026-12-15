"""Numbers for an_frag.md tables (headline convention 0.4 * 796/897 * mrr5)."""
import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 0.4 * 796 / 897


def get(name):
    return json.loads((W / name).read_text(encoding="utf-8"))


for name in ("an_frag_warm2.json", "an_frag_cold.json"):
    d = get(name)
    m, b = d["mrr5_merge"], d["boot"]
    print("=" * 90)
    print(name, "wall", round(d["wall_secs"], 1), "tasks", d["n_tasks"],
          "anchors", sum(r.get("n_analog", 0) for r in d["rows"]))
    arms = ("amean", "amax", "frag_mean", "frag_max", "frag_cov", "gate", "hybrid")
    base = m["rank_m5_amean"]
    print(f"deployed m5 {base:.5f}  headline {Q * base:.5f}")
    for a in arms:
        v = m[f"rank_m5_{a}"]
        bb = b.get(f"rank_m5_{a}_vs_amean")
        ci = f" [{bb['lo95']:+.5f},{bb['hi95']:+.5f}] p={bb['p_le0']:.3f}" if bb else ""
        print(f"  {a:10s} m5 {v:.5f}  d {v - base:+.5f}  headline {Q * v:.5f}{ci}")
    # best level any fragment-family arm reaches over the whole grid
    best = max(((m[f"rank_m{i}_{a}"], a, lam) for i, lam in enumerate((0.1, 0.2, 0.3, 0.5, 0.75), 1)
                for a in ("frag_mean", "frag_max", "frag_cov", "gate", "hybrid")))
    print("best fragment-family level over grid:", best)
    print("frag_mean by lambda:", [round(m[f"rank_m{i}_frag_mean"], 5) for i in range(1, 6)])
    print("hybrid by lambda:", [round(m[f"rank_m{i}_hybrid"], 5) for i in range(1, 6)])
    print("amean by lambda:", [round(m[f"rank_m{i}_amean"], 5) for i in range(1, 6)])
