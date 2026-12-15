"""AN-PAIR per-task diagnostics: win/loss vs the control at the deployed slot."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ARMS = ("pair", "paird", "pairb", "pairbd")


def m(v):
    r = float(v) if v == v else 1e6
    return 1.0 / (2 * max(r, 1)) if r <= 5 else 0.0


for tag, path in (("warm", "an_pair_warm.json"), ("cold", "an_pair_cold.json")):
    p = WORK / path
    if not p.exists():
        print(f"== {tag}: missing {path}")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d["rows"]
    ctl = [r for r in rows if r.get("rank_m5_cosd") is not None]
    print(f"\n== {tag}: {len(ctl)} tasks with an arm pick, wall {d['wall_secs']:.1f} s")
    for a in ARMS:
        win = loss = eq = 0
        dtt = []
        for r in ctl:
            base, arm = m(r["rank_m5_cosd"]), m(r.get("rank_m5_" + a))
            if arm > base:
                win += 1
            elif arm < base:
                loss += 1
            else:
                eq += 1
            x, y = r.get("tt_" + a), r.get("tt_cosd")
            if x == x and y == y:
                dtt.append(float(x) - float(y))
        print(f"  {a:7s} better {win:3d} worse {loss:3d} equal {eq:3d}   "
              f"mean d(TT of five) {sum(dtt) / max(len(dtt), 1):+.4f}")
