import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
NB = ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb"
needle = sys.argv[1] if len(sys.argv) > 1 else "DUAL_MODE_MAX_PPM"

nb = json.loads(NB.read_text(encoding="utf-8"))
for ci, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if "FROZEN_B64" not in src and "base64" not in src:
        continue
    # find b64 literals (long runs)
    for m in re.finditer(r"[A-Za-z0-9+/=]{200,}", src):
        blob = m.group(0)
        try:
            dec = base64.b64decode(blob)
        except Exception:
            continue
        # zlib? try raw text first
        txt = None
        try:
            txt = dec.decode("utf-8")
            if "def " in txt or "import" in txt:
                pass
            else:
                txt = None
        except Exception:
            txt = None
        if txt is None:
            try:
                import zlib
                txt = zlib.decompress(dec).decode("utf-8")
            except Exception:
                continue
        if needle in txt:
            print(f"cell {ci}: decoded blob {len(txt)} chars contains {needle!r}")
            for j, ln in enumerate(txt.splitlines()):
                if needle in ln:
                    print(f"  line {j+1}: {ln.strip()[:150]}")
            # context of the assignment
            idx = txt.find(needle + " =")
            if idx >= 0:
                print("  assignment context:")
                print("\n".join("    " + x for x in txt[max(0, idx - 200):idx + 120].splitlines()[-6:]))
            # where is it read?
            for mm in re.finditer(r".{0,80}" + needle + r".{0,80}", txt):
                print("  ref:", mm.group(0).replace("\n", " ")[:150])
            break
