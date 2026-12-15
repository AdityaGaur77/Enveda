import json, sys
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "analog_bench.json").read_text())
print("keys:", list(d.keys()))
rows = d["rows"]
print("rows:", len(rows))
print("first row keys:", list(rows[0].keys()))
print("meta:", {k: v for k, v in d.items() if k != "rows"})
