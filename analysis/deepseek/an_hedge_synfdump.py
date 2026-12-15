"""Build a synthetic A-style dump and run the full eval path on it (smoke)."""
import json, random
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
rng = random.Random(7)
BASE = "CCO" , "c1ccccc1O", "CC(=O)O", "CCN", "c1ccncc1", "CCCCO", "CCC=O", "c1ccc(cc1)O", "CCCCN", "CC(C)O"
rows = []
for i in range(40):
    key = f"K{i:03d}"
    # merged list: r1, r2 near copy of r1 sometimes, others random
    r1 = BASE[i % len(BASE)]
    near = rng.random() < 0.5
    r2 = "OCc1ccccc1" if near else BASE[(i + 3) % len(BASE)]
    rest = [BASE[(i + j) % len(BASE)] for j in range(4, 12)]
    merged = [r1, r2] + rest
    kinds = ["base"] + ["new"] + ["base", "new"] * 5
    truth_pos = rng.choice([1, 2, 3, 5, 0, 0, 2, 7])
    truth_id = merged[truth_pos - 1] if truth_pos else "CCCC"
    rows.append(dict(key=key, status="ok", n_analog=5, n_new=5, truth_rank=truth_pos,
                     merged25=merged, kinds=kinds,
                     reps={s: s for s in merged}, secs=0.0))
(W / "an_hedge_a_smoke.json").write_text(json.dumps(dict(nb="smoke", n=len(rows), rows=rows)))
print("wrote smoke dump")
