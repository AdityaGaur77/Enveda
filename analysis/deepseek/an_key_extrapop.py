import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_key_bookkeeping.json").read_text(encoding="utf-8"))
for r in d["results"]:
    if r["population"].startswith("local_commit"):
        print(json.dumps({k: r[k] for k in ("population", "n_lists", "n_rows", "n_lists_with_collisions",
                                            "n_collision_groups", "n_excess_slots",
                                            "n_lists_rank1_in_collision", "n_invalid_rows",
                                            "n_rank1_key_mismatch", "n_row_key_mismatch",
                                            "unique_smiles", "unique_smiles_key_mismatch")}, indent=1))
print("pops", [r["population"] for r in d["results"]])
