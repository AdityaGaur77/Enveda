import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "formula_bench_smoke.json").read_text())
for r in d["rows"]:
    print({k: r.get(k) for k in ["key", "truth_formula", "truth_formula_in_window", "n_keys", "n_formulas",
                                 "rank_model", "rank_blend", "fr_ex", "fr_ll", "fr_row", "fr_pop",
                                 "oracle_n", "oracle_rank_model", "oracle_rank_blend",
                                 "r1_ex", "r3_ex", "r1_ll", "r3_ll", "r1_row", "r3_row", "secs"]})
