import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))
print("keys", list(d.keys()))
rows = d["rows"]
print("n rows", len(rows))
print("row keys", sorted(rows[0].keys()))
print(json.dumps(rows[0], indent=1)[:2000])
