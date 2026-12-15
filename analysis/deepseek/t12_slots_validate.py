"""Independent consistency checks for T12_SLOTS outputs and the proposed snippet."""
import ast
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
a = json.loads((W / "t12_slots_audit.json").read_text())
n1 = json.loads((W / "n1_leakfree_san.json").read_text())
rows = a["per_list"]
stored_ranks = Counter(str(r["stored_base_rank"]) for r in rows)
assert dict(stored_ranks) == n1["diagnostics"]["base_truth_ranks"], (stored_ranks, n1["diagnostics"]["base_truth_ranks"])
stored_mrr = sum(1 / r["stored_base_rank"] if r["stored_base_rank"] else 0 for r in rows) / len(rows)
assert a["audit"]["lists_changed_by_fix"] == 0
assert a["audit"]["recoverable_missing_slots"] == 0
assert all(r["pool_n"] < 25 for r in rows if r["top_n"] < 25)
assert all(r["unique_valid_identities_in_full_pool"] == r["pool_n"] for r in rows if r["top_n"] < 25)
assert all(r["fixed_n"] == r["top_n"] for r in rows)
assert all(r["delta_rr"] == r["delta_rr_k14"] == r["stored_delta_rr"] == 0 for r in rows)
ast.parse((ROOT / "analysis/deepseek/t12_slots_cell42_patch.py").read_text())
short_sizes = Counter(r["top_n"] for r in rows if r["top_n"] < 25)
out = dict(
    stored_baseline_mrr25=stored_mrr,
    stored_rank_counts=dict(sorted(stored_ranks.items(), key=lambda x: int(x[0]))),
    matches_n1_stored_rank_distribution=True,
    official_baseline_mrr25=a["price"]["baseline_mrr25"],
    short_list_size_counts=dict(sorted(short_sizes.items())),
    short_lists=[dict(qk=r["qk"], n=r["top_n"], missing=r["missing_slots"], half=r["h"])
                 for r in rows if r["top_n"] < 25],
    proposed_patch_syntax_valid=True,
    pools_with_deeper_nonunique_or_invalid_rows=sum(r["unique_valid_identities_in_full_pool"] != r["pool_n"] for r in rows),
    short_pools_have_no_deeper_fill_identity=True,
    fix_is_exact_no_op=True,
)
(W / "t12_slots_validation.json").write_text(json.dumps(out, indent=1), encoding="utf8")
print(json.dumps({k: v for k, v in out.items() if k != "short_lists"}, indent=1))
