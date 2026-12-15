"""Print the AN-PAIR report tables from the bench JSONs (warm and cold)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"


def table(path, tag):
    d = json.loads((WORK / path).read_text(encoding="utf-8"))
    met = d["mrr5_merge"]
    boot = d["boot"]
    diag = d["diag"]
    print(f"\n#### {tag}: wall {d['wall_secs']:.1f} s @ {d['workers']} workers, "
          f"control {d['control_mrr5']:.5f} vs reference {d['reference']} "
          f"({'MATCH' if d['control_matches_reference'] else 'MISMATCH'})")
    print(f"{'arm':8s} {'m5':>8s} {'delta':>9s} {'95% CI':>20s} {'p':>6s} {'cos':>5s} {'jac':>5s} "
          f"{'chg':>5s} {'meanTT':>7s} {'headline':>9s}")
    for a in d["arms"]:
        m = met[f"rank_m5_{a}"]
        b = boot.get(f"rank_m5_{a}")
        if b:
            dl, ci, p = b["mean"], f"[{b['lo95']:+.4f},{b['hi95']:+.4f}]", b["p_le0"]
        else:
            dl, ci, p = 0.0, "-", 0.0
        x = diag[a]
        print(f"{a:8s} {m:8.5f} {dl:+9.5f} {ci:>20s} {p:6.3f} {x['mean_modcos']:5.3f} "
              f"{x['jaccard_vs_control']:5.2f} {x['changed']:5.2f} {x['mean_tt']:7.3f} "
              f"{x['gain']:9.5f}")
    lam = [f"{'lam':>8s}"] + [f"{a:>9s}" for a in d["arms"]]
    print(" ".join(lam))
    for i in (1, 2, 3, 4, 5):
        row = [f"{d['model_lams'][i-1]:8.2f}"] + [f"{met.get(f'rank_m{i}_{a}', float('nan')):9.5f}"
                                                 for a in d["arms"]]
        print(" ".join(row))
    h = d["headroom"]
    print(f"headroom: pool best Tanimoto {h['ttmax_pool']:.3f} vs selected {h['tt5_control']:.3f} "
          f"(+{h['delta']:.3f}); oracle mrr5 {h['oracle_mrr5']:.5f}")
    return d


if __name__ == "__main__":
    for path, tag in (("an_pair_warm.json", "warm"), ("an_pair_cold.json", "cold")):
        if (WORK / path).exists():
            table(path, tag)
        else:
            print(f"missing {path}")
