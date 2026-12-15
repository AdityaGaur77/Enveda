"""Compact, report-ready view of an_key_evidence.json."""
import json
import sys
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
name = sys.argv[1] if len(sys.argv) > 1 else "an_key_evidence.json"
d = json.loads((W / name).read_text(encoding="utf-8"))
print("meta", {k: d.get(k) for k in ("rdkit", "wall_secs", "workers", "definition", "score", "duplicate_policy")})
print("errors", len(d.get("errors", [])), d.get("errors", [])[:10])
print("leak_drops", d.get("leak_drops"))
print("reconciliation", json.dumps(d.get("reconciliation"), indent=1)[:2500])
for k, s in d["summary"].items():
    print("\n==", k, "n", s["n"], "untreated", s["untreated"])
    for key in ("max_mrr25", "max_top1", "raw_order_official_truth_mrr25", "raw_existing_raw_truth_mrr25",
                "molecules_with_multi_groups", "truth_in_multi_group", "n_scored_rows",
                "n_distinct_scored_smiles", "n_raw_keys", "n_official_identities",
                "n_exact_duplicate_rows", "n_multi_groups", "n_excess_variants", "max_group_size"):
        print(" ", key, "=", s.get(key))
    print("  control max_vs_raw_order_official", s.get("max_vs_raw_order_official"))
    for arm in ("sum", "lse"):
        a = s["arms"][arm]
        print(f"  {arm}: mrr {a['mrr25']:.6f} d {a['delta_mrr25']:+.6f} "
              f"CI [{a['lo95']:+.6f},{a['hi95']:+.6f}] p<=0 {a['p_le0']:.5f} "
              f"W/L/T {a['rank_wins']}/{a['rank_losses']}/{a['rank_ties']} "
              f"top1 chg {a['top1_changes']} W/L/O {a['top1_wins']}/{a['top1_losses']}/{a['top1_other_changes']}")
        ex = a["transition_examples"]
        print("   transitions", len(ex), ex[:4])
