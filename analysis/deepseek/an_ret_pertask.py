import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def mrr(r):
    try:
        r = float(r)
    except (TypeError, ValueError):
        return 0.0
    return 1.0 / (2.0 * max(r, 1.0)) if r <= 5 else 0.0


for name in ("an_ret_warm_wide.json", "an_ret_cold_wide.json"):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    ctl = d["control"]
    print("\n==", name, "control", ctl, round(d["mrr5_merge"]["rank_m5_" + ctl], 5))
    for a in ("mix3", "mix4", "mixw", "mix3d", "mix4d", "mixwd"):
        k = "rank_m5_" + a
        b = d["boot"].get(k) or {}
        bw = dict(better=0, worse=0, same=0)
        for r in d["rows"]:
            x, y = mrr(r.get(k)), mrr(r.get("rank_m5_" + ctl))
            bw["better" if x > y else "worse" if x < y else "same"] += 1
        print(f"{a:6s} m5 {d['mrr5_merge'][k]:.5f} d {b.get('mean', 0):+.5f} "
              f"[{b.get('lo95', 0):+.4f},{b.get('hi95', 0):+.4f}] p {b.get('p_le0', 0):.3f} {bw}")
    rows = d["rows"]
    tm = [r["t_model"] for r in rows if r.get("t_model") is not None]
    print("wall", round(d["wall_secs"], 1), "t_model mean", round(sum(tm) / len(tm), 2),
          "max", round(max(tm), 2), "sum", round(sum(tm), 1))
    print("pool sizes: zero", sum(1 for r in rows if r["n_pool"] == 0),
          "median", sorted(r["n_pool"] for r in rows)[len(rows) // 2])
