"""Extract and compare the embedded VT modules of kz (0.514) and exp365 (parent512)."""
import base64, json, re, hashlib
from pathlib import Path

KZ = Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb")
E365 = Path(r"ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock/casmi26-exp365-parent512-icegl065-r1lock.ipynb")
OUT = Path(r"analysis/deepseek/work/parent512")
OUT.mkdir(parents=True, exist_ok=True)

B64 = re.compile(r"'([A-Za-z0-9_.]+\.py)':\s*'((?:[A-Za-z0-9+/=]|\\)+)'")

def blobs(nb_path):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "\n".join("".join(c.get("source", "")) for c in nb["cells"] if c["cell_type"] == "code")
    out = {}
    for m in B64.finditer(src):
        name, raw = m.group(1), m.group(2)
        try:
            out[name] = base64.b64decode(raw.replace("\\n", "")).decode("utf-8")
        except Exception as e:
            out[name] = f"!! decode failed: {e}"
    return out

kz = blobs(KZ); e365 = blobs(E365)
print("kz modules:", {k: len(v) for k, v in kz.items()})
print("e365 modules:", {k: len(v) for k, v in e365.items()})
for name in sorted(set(kz) | set(e365)):
    a, b = kz.get(name), e365.get(name)
    if a is None or b is None:
        print(f"\n{name}: only in {'e365' if a is None else 'kz'}")
        continue
    same = hashlib.sha256(a.encode()).hexdigest() == hashlib.sha256(b.encode()).hexdigest()
    print(f"\n{name}: kz {len(a)} e365 {len(b)} identical={same}")
    if not same:
        (OUT / f"kz_{name}").write_text(a, encoding="utf-8")
        (OUT / f"e365_{name}").write_text(b, encoding="utf-8")

# where is PS implemented?
src = e365.get("vt_core.py", "")
print("\n=== PS mentions in e365 vt_core.py ===")
for ln in src.splitlines():
    if re.search(r"\bPS\b|pid|parent|minm|gate", ln):
        print("  ", ln[:160])
