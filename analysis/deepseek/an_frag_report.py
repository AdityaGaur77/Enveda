"""Summarise an_frag_*.json: deployed control vs fragment arms, per lambda, with CIs."""
import json
import sys
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
ARMS = ("amean", "amax", "frag_mean", "frag_max", "frag_cov", "gate", "hybrid")


def show(name):
    p = W / name
    if not p.is_file():
        print(name, "MISSING")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    m, boot = d["mrr5_merge"], d["boot"]
    print(f"\n=== {name}  n={d['n_tasks']}  wall={d['wall_secs']:.0f}s  workers={d['workers']}")
    print(f"base mrr5 (1/r): model {d['metrics']['rank_model']['mrr5']:.5f} "
          f"blend {d['metrics']['rank_blend']['mrr5']:.5f} pop {d['metrics']['rank_pop']['mrr5']:.5f}")
    hdr = f"{'lambda':>7s} " + " ".join(f"{a:>10s}" for a in ARMS)
    print(hdr)
    for i, lam in enumerate((0.1, 0.2, 0.3, 0.5, 0.75), 1):
        vals = []
        for a in ARMS:
            v = m.get(f"rank_m{i}_{a}")
            vals.append("     -    " if v is None else f"{v:10.5f}")
        print(f"{lam:7.2f} " + " ".join(vals))
    print(f"{'no-fuse':>7s} " + " ".join(
        f"{m.get('rank_' + a, float('nan')):10.5f}" for a in ARMS))
    print("\nfragment arms vs the deployed arm at the same lambda (paired bootstrap, 5-slot mrr):")
    for arm in ARMS[2:]:
        for i, lam in enumerate((0.1, 0.2, 0.3, 0.5, 0.75), 1):
            b = boot.get(f"rank_m{i}_{arm}_vs_amean")
            if b is None:
                continue
            print(f"  {arm:10s} lam {lam:4.2f}: dmean {b['mean']:+.5f} "
                  f"95% [{b['lo95']:+.5f},{b['hi95']:+.5f}] p<=0 {b['p_le0']:.3f}")
    for arm in ARMS[2:]:
        b = boot.get(f"rank_{arm}_vs_model")
        if b is None:
            continue
        print(f"  {arm:10s} no-fuse: dmean {b['mean']:+.5f} "
              f"95% [{b['lo95']:+.5f},{b['hi95']:+.5f}] p<=0 {b['p_le0']:.3f}")
    print("\nper-task diagnostics:")
    rows = d["rows"]
    nf = [r.get("n_frag", 0) for r in rows]
    ef = [r.get("expl_frac", 0.0) for r in rows]
    nm = [r.get("n_match", 0) for r in rows]
    n_an = [r.get("n_analog", 0) for r in rows]
    import statistics as st
    print(f"  anchors/task mean {st.mean(n_an):.2f}  fragments/task mean {st.mean(nf):.1f} "
          f"max {max(nf)}  containment hits mean {st.mean(nm):.0f}  "
          f"explained share mean {st.mean(ef):.3f}")
    print(f"  tasks with >=1 fragment: {sum(1 for x in nf if x)}/100  "
          f"tasks with explained share>0.5: {sum(1 for x in ef if x > 0.5)}")


for name in sys.argv[1:] or ["an_frag_warm.json", "an_frag_cold.json"]:
    show(name)
