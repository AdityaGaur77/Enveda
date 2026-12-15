import json
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
mf = json.load(open(R / "work/out_v69-fair0/run_manifest.json"))
print(json.dumps(mf, indent=1)[:4000])
