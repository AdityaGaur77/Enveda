from pathlib import Path

p = Path(r"ext/ahmedberatozer__casmi26-v3-models/code/casmi/derive.py")
raw = p.read_bytes()
print("bytes", len(raw))
txt = raw.decode("utf-8", "replace")
print("defs:", [l.split("(")[0][4:] for l in txt.splitlines() if l.startswith("def ")][:30])
print(txt[:1200])
