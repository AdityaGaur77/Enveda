import json
import os

ROOT = r"C:\Users\adity\Downloads\Enveda"

# calibration result (fixed window)
p = os.path.join(ROOT, r"analysis\deepseek\out_class3\channel_calib.json")
if os.path.exists(p):
    print(json.dumps(json.load(open(p)), indent=1))
else:
    print("calib not ready")

# sim_glacier interface
src = open(os.path.join(ROOT, "analysis", "synth", "sim_glacier.py"), encoding="utf-8").read()
lines = src.splitlines()
print("\n== sim_glacier.py lines:", len(lines))
print("\n".join(lines[:80]))
