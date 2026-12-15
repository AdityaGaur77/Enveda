import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("series_premise.json", "series_graph.json", "series_test_graph.json", "series_sim_graph.json"):
    p = W / name
    if not p.exists():
        print(name, "MISSING")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    print("==", name, "keys:", list(d)[:20])
    for k, v in d.items():
        if isinstance(v, (int, float, str)):
            print("   ", k, "=", v)
        elif isinstance(v, list):
            print("   ", k, "list len", len(v))
        elif isinstance(v, dict):
            print("   ", k, "dict keys", list(v)[:8])
