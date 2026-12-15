import json
import sys
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
name = sys.argv[1] if len(sys.argv) > 1 else "an_ret_warm_wide.json"
d = json.loads((W / name).read_text(encoding="utf-8"))
print("arms", d["arms"])
print("control", d["control"], "primary", d["primary"], "primary_strict", d["primary_strict"])
print("headroom", {k: round(float(v), 4) for k, v in d["headroom"].items()})
print("metrics", {k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                  for k, v in d["metrics"].items()})
m = d["mrr5_merge"]
print("mrr5 keys with non-zero:", {k: round(float(v), 5) for k, v in m.items() if abs(float(v)) > 1e-9})
rows = d["rows"]
tm = [r["t_model"] for r in rows if r.get("t_model") is not None]
print("tasks", len(rows), "t_model mean", round(sum(tm) / len(tm), 2),
      "max", round(max(tm), 2), "sum", round(sum(tm), 1))
print("pool sizes", sorted({r["n_pool"] for r in rows})[:5], "...")
