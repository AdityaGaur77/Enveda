import re, sys, base64, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
s = open(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up\cell07.py", encoding="utf-8", errors="replace").read()
m = re.search(r"FROZEN_B64 = '([A-Za-z0-9+/=]+)'", s)
blob = base64.b64decode(m.group(1))
out = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_frozen_0465.ipynb"
open(out, "wb").write(blob)
import hashlib
print("sha256", hashlib.sha256(blob).hexdigest())
nb = json.loads(blob)
print("cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    first = src.strip().splitlines()[:1]
    print(f"{i:3d} [{c['cell_type']:8s}] {len(src):7d} {first[0][:90] if first else ''}")
