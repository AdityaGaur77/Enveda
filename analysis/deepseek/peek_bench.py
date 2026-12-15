import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ["formula_bench.json"]:
    p = W / name
    d = json.loads(p.read_text())
    print(name, "keys", list(d.keys()), "n", d.get("n"), "rows", len(d.get("rows", [])))
    rows = d.get("rows", [])
    if rows:
        print("row keys:", list(rows[0].keys()))
        print(json.dumps(rows[0], indent=1)[:1200])
