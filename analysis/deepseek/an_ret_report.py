"""Read the AN-RET result JSONs and print the tables used in an_ret.md."""
import json
import sys
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897


def mrr(r):
    try:
        r = float(r)
    except (TypeError, ValueError):
        return 0.0
    return 1.0 / (2.0 * max(r, 1.0)) if r <= 5 else 0.0


def load(name):
    p = W / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def table(d, title):
    if d is None:
        print(f"\n## {title}\n(missing)")
        return
    m, ctl = d["mrr5_merge"], d.get("control", "cosd")
    print(f"\n## {title}   n={d['n_tasks']}  wall={d['wall_secs']:.1f}s")
    print(f"control {ctl} = {m['rank_m5_' + ctl]:.5f}  reference {d.get('reference')}  "
          f"match={d.get('control_matches_reference')}  "
          f"gain={0.4 * Q * m['rank_m5_' + ctl]:+.5f}")
    print(f"{'arm':8s} {'m5':>8s} {'gain':>8s} {'d':>8s} {'95% CI':>19s} {'p<=0':>6s} "
          f"{'cos':>5s} {'jac':>5s} {'chg':>5s} {'tt':>5s} {'ttmax':>5s}")
    for a in d["arms"]:
        k = "rank_m5_" + a
        b = d["boot"].get(k)
        dd = f"{b['mean']:+.5f}" if b else "-"
        ci = f"[{b['lo95']:+.4f},{b['hi95']:+.4f}]" if b else "-"
        p = f"{b['p_le0']:.3f}" if b else "-"
        g = d["diag"][a]
        print(f"{a:8s} {m[k]:8.5f} {0.4 * Q * m[k]:8.5f} {dd:>8s} {ci:>19s} {p:>6s} "
              f"{g['mean_modcos']:5.2f} {g['jaccard_vs_control']:5.2f} {g['changed']:5.2f} "
              f"{g['mean_tt']:5.3f} {g['mean_ttmax']:5.3f}")
    h = d["headroom"]
    print(f"headroom pool_ttmax {h['ttmax_pool']:.3f} selected {h['tt5_control']:.3f} "
          f"delta {h['delta']:+.3f} oracle m5 {h['oracle_mrr5']:.5f}")
    print("lambda sweep (m1..m5):")
    for a in d["arms"]:
        vals = [m.get(f"rank_m{i}_{a}") for i in (1, 2, 3, 4, 5)]
        if all(v is not None for v in vals):
            print(f"  {a:8s} " + " ".join(f"{v:.5f}" for v in vals))
    for prim in (d.get("primary"), d.get("primary_strict")):
        if not prim:
            continue
        better = worse = same = 0
        for r in d["rows"]:
            x, y = mrr(r.get("rank_m5_" + prim)), mrr(r.get("rank_m5_" + ctl))
            if x > y:
                better += 1
            elif x < y:
                worse += 1
            else:
                same += 1
        print(f"per-task {prim} vs {ctl}: better {better}, worse {worse}, same {same}")


def main():
    names = sys.argv[1:] or ["an_ret_warm_wide.json", "an_ret_cold_wide.json"]
    for n in names:
        table(load(n), n)


if __name__ == "__main__":
    main()
