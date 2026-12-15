import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "big_depth_bench.json").read_text())
rows = d["rows"]
for c in ("rank_pop", "rank_model", "rank_blend"):
    r = sorted(x[c] for x in rows if x[c] is not None)
    print(c, "ranks<=5:", [int(x) for x in r if x <= 5], "ranks<=25:", sum(x <= 25 for x in r),
          "top60", sum(x <= 60 for x in r), "median", sorted(r)[len(r) // 2])
