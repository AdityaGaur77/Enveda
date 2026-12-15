import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("an_full_warm.json", "an_full_cold.json"):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    print("=" * 20, name)
    print({k: v for k, v in d.items() if k not in ("rows", "summary")})
    for k, v in d.get("summary", {}).items():
        print("--", k, json.dumps(v)[:900])
