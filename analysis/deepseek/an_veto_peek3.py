import json
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "an_mix_results.json").read_text())
print(list(d.keys()))
for k, v in d.items():
    if isinstance(v, dict):
        print(k, list(v.keys())[:20])
    else:
        print(k, str(v)[:300])
