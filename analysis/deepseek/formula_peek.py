import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("formula_bench.json", "formula_bench_smoke.json"):
    p = W / name
    if not p.exists():
        print(name, "MISSING")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d.get("rows", [])
    print(name, "n=", d.get("n"), "rows=", len(rows))
    if rows:
        print("  keys:", sorted(rows[0].keys()))
