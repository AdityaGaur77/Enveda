import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "series_measure.json").read_text(encoding="utf-8"))
for k, v in d.items():
    if k == "ci":
        continue
    print(k, "=", json.dumps(v) if not isinstance(v, str) else v)
print()
print("CI")
print(json.dumps(d.get("ci"), indent=1))
