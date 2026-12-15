import json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.load(open(W / "n1_leakfree.json"))
print(json.dumps(d["diagnostics"], indent=1, default=str)[:2500])
for r in d["results"]:
    print({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "units", "half0", "half1", "jitter_p95")})
