"""Print compact views of AN-KEY outputs. Usage: py an_key_show.py <name> [<name> ...]"""
import json
import sys
from pathlib import Path

W = Path(__file__).resolve().parent / "work"

for name in sys.argv[1:]:
    p = W / name
    d = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 30, name)
    if "results" in d:
        print(json.dumps({k: v for k, v in d.items() if k != "results"}, indent=1)[:1500])
        for r in d["results"]:
            print("\n--", r["population"], r["note"])
            for k in ("n_lists", "n_rows", "length_counts", "n_invalid_rows", "n_lists_with_invalid",
                      "n_lists_with_collisions", "n_collision_groups", "n_collision_pairs",
                      "n_excess_slots", "n_lists_rank1_in_collision", "n_lists_with_tuple_collisions",
                      "n_tuple_excess_slots", "n_lists_with_current_collisions", "n_current_excess_slots",
                      "n_rank1_key_mismatch", "n_rank1_valid_key_mismatch", "n_rank1_invalid",
                      "n_row_key_mismatch", "n_row_valid_key_mismatch", "n_rank1_stored_key_mismatch",
                      "n_row_stored_key_mismatch", "n_rows_with_stored_key", "unique_smiles",
                      "unique_smiles_key_mismatch", "rates", "short_lists"):
                if k in r:
                    print(" ", k, "=", r[k])
    elif "summary" in d:
        print(json.dumps({k: v for k, v in d.items() if k not in ("rows", "summary")}, indent=1)[:3000])
        for k, s in d["summary"].items():
            print("\n--", k, json.dumps({kk: vv for kk, vv in s.items()}, indent=1)[:3000])
    else:
        print(json.dumps(d, indent=1)[:4000])
