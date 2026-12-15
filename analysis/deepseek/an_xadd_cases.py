"""List/vote/rank changes for the AN_XADD report; lightweight post-processing only."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"


def main():
    scores = json.loads((W / "an_xadd_scores.json").read_text(encoding="utf-8"))
    cases = []
    for scenario in scores["scenarios"]:
        anchors = pd.read_parquet(W / ("an_xadd_anchors_%s.parquet" % scenario))
        for arm in ("all", "orphan"):
            for r in scores["rows"]:
                prefix = scenario + "__" + arm
                native = scenario + "__native"
                old_new = r.get(native + "__new_keys", []) or []
                new_new = r.get(prefix + "__new_keys", []) or []
                dr = r[prefix + "__rr25"] - r[native + "__rr25"]
                dv = r[prefix + "__truth_vote"] - r[native + "__truth_vote"]
                if old_new == new_new and abs(dr) < 1e-12 and abs(dv) < 1e-12:
                    continue
                cross = anchors[(anchors.key == r["key"]) & (anchors.arm == arm) &
                                (anchors.qadd != anchors.ladd)]
                cases.append(dict(
                    scenario=scenario, arm=arm, key=r["key"],
                    native_rank=r[native + "__rank_exact"], arm_rank=r[prefix + "__rank_exact"],
                    delta_rr25=dr, native_truth_vote=r[native + "__truth_vote"],
                    arm_truth_vote=r[prefix + "__truth_vote"], delta_truth_vote=dv,
                    truth_best_pair=r.get(prefix + "__truth_best_pair"),
                    truth_best_libkey=r.get(prefix + "__truth_best_libkey"),
                    native_new=old_new, arm_new=new_new,
                    cross_anchors=cross[["prank", "libkey", "qadd", "ladd", "modcos",
                                         "native_library_key"]].to_dict("records")))
    (W / "an_xadd_cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    lines = []
    for c in cases:
        lines.append(f"## {c['scenario']} / {c['arm']} / {c['key']}")
        lines.append(f"- rank {c['native_rank']} -> {c['arm_rank']}; delta RR {c['delta_rr25']:+.6f}; "
                     f"truth vote {c['native_truth_vote']:.6f} -> {c['arm_truth_vote']:.6f}; "
                     f"best pair {c['truth_best_pair']}; best libkey {c['truth_best_libkey']}")
        lines.append(f"- native new: {c['native_new']}")
        lines.append(f"- arm new: {c['arm_new']}")
        lines.append(f"- cross anchors: {c['cross_anchors']}")
    (W / "an_xadd_cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("cases", len(cases))
    for c in cases:
        print(c["scenario"], c["arm"], c["key"], "rank", c["native_rank"], "->", c["arm_rank"],
              "dRR", round(c["delta_rr25"], 6), "dVote", round(c["delta_truth_vote"], 6),
              "best", c["truth_best_pair"], c["truth_best_libkey"])


if __name__ == "__main__":
    main()
