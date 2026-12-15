"""Inspect kz serialisation style and locate the VT cell."""
import json
from pathlib import Path

p = Path(r"kaggle/p514-kz/casmi26-p514-kz.ipynb")
raw = p.read_text(encoding="utf-8")
print("head:", raw[:180].replace("\n", "\\n"))
print("bytes:", p.stat().st_size, "chars:", len(raw))
nb = json.loads(raw)
print("cells:", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", ""))
    if "_VT_FILES" in src or "VT_CFG" in src:
        print("VT cell index", i, "type", c["cell_type"], "chars", len(src), "source is", type(c["source"]).__name__,
              "lines", len(c["source"]) if isinstance(c["source"], list) else 1)
# roundtrip size for both styles
for name, kw in (("compact", dict(separators=(",", ":"), ensure_ascii=False)),
                 ("default", dict(ensure_ascii=False))):
    s = json.dumps(nb, **kw)
    print(name, "roundtrip bytes:", len(s.encode("utf-8")))
