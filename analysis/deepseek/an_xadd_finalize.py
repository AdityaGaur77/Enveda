"""Turn AN_XADD audit/score artifacts into compact result tables (no model or library reads)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
SCENARIOS = ("warm", "cold", "colder")


def f(x, n=5):
    return f"{x:+.{n}f}"


def main():
    audit = json.loads((W / "an_xadd_audit.json").read_text(encoding="utf-8"))
    scores = json.loads((W / "an_xadd_scores.json").read_text(encoding="utf-8"))
    summary = scores["summary"]
    rows = scores["rows"]
    result = {"scenarios": {}, "native_parity": {}, "leak_hits": {}}
    lines = []
    lines.append("scenario | arm | anchors (queries) | extra vs native | other-form-only | new coverage | MRR@25 native -> arm | delta [paired 95% CI] | RR up/down | truth vote up | extra truth insertions")
    lines.append("---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:")
    for scenario in SCENARIOS:
        a = audit["scenarios"][scenario]
        result["native_parity"][scenario] = a["parity"]
        result["leak_hits"][scenario] = a["leak_hits"]
        result["scenarios"][scenario] = {"arms": a["arms"], "score": summary[scenario],
                                         "pair_table": a["pair_table"], "retrieval": a["retrieval"]}
        native = a["arms"]["native"]
        for arm in ("all", "orphan"):
            aa = a["arms"][arm]
            s = summary[scenario][arm]
            list_changed = 0
            for r in rows:
                old = r.get(scenario + "__native__new_keys", []) or []
                new = r.get(scenario + "__" + arm + "__new_keys", []) or []
                list_changed += int(old != new)
            result["scenarios"][scenario].setdefault("list_changes", {})[arm] = list_changed
            line = (f"{scenario} | {arm} | {aa['anchors']} ({aa['queries']}) | "
                    f"{aa['extra_query_structure_anchors_vs_native']} | {aa['other_form_only_anchors']} | "
                    f"{aa['new_query_coverage_vs_native']} | {summary[scenario]['native_mrr25']:.5f} -> {s['mrr25']:.5f} | "
                    f"{f(s['delta_vs_native'])} [{f(s['ci95'][0])}, {f(s['ci95'][1])}] | "
                    f"{s['gained_queries']}/{s['harmed_queries']} | {s['truth_vote_increase_queries']} | "
                    f"{s['extra_truth_new_insertions']}")
            lines.append(line)
    lines.append("")
    lines.append("Analogue-order diagnostic (not the emitted-list metric):")
    lines.append("")
    lines.append("scenario | arm | native MRR@25 | arm MRR@25 | delta [paired 95% CI]")
    lines.append("---|---|---:|---:|---:")
    for scenario in SCENARIOS:
        for arm in ("all", "orphan"):
            s = summary[scenario][arm]
            n = summary[scenario]["native"]
            lines.append(f"{scenario} | {arm} | {n['analog_mrr25']:.5f} | {s['analog_mrr25']:.5f} | "
                         f"{f(s['analog_delta_vs_native'])} [{f(s['analog_ci95'][0])}, {f(s['analog_ci95'][1])}]")
    lines.append("")
    lines.append("Native exact-list validation:")
    for scenario in SCENARIOS:
        lines.append(f"- {scenario}: exact mrr5={summary[scenario]['native']['mrr5_exact']:.5f}; "
                     f"model MRR@25={summary[scenario]['model_mrr25']:.5f}; "
                     f"native MRR@25={summary[scenario]['native_mrr25']:.5f}; "
                     f"parity={result['native_parity'][scenario]['exact_key_rank_rows']} rows; "
                     f"leaks={result['leak_hits'][scenario]}")
    lines.append("")
    lines.append("Changed exact-list reciprocal ranks:")
    changes = []
    for scenario in SCENARIOS:
        for r in rows:
            for arm in ("all", "orphan"):
                delta = r[scenario + "__" + arm + "__rr25"] - r[scenario + "__native__rr25"]
                if abs(delta) > 1e-12:
                    changes.append(dict(scenario=scenario, arm=arm, key=r["key"], delta_rr25=delta,
                                        native_rank=r[scenario + "__native__rank_exact"],
                                        arm_rank=r[scenario + "__" + arm + "__rank_exact"],
                                        native_vote=r[scenario + "__native__truth_vote"],
                                        arm_vote=r[scenario + "__" + arm + "__truth_vote"],
                                        best_pair=r.get(scenario + "__" + arm + "__truth_best_pair"),
                                        best_libkey=r.get(scenario + "__" + arm + "__truth_best_libkey")))
    result["rr_changes"] = changes
    if not changes:
        lines.append("- none")
    else:
        lines.append("")
        lines.append(pd.DataFrame(changes).to_string(index=False))
    (W / "an_xadd_final_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (W / "an_xadd_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
