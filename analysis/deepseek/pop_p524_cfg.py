"""Dump a511 cell 20 pxm_merge scoring section (tail)."""
import json
from pathlib import Path

p = Path(r"C:/Users/adity/Downloads/Enveda/kaggle/a511/casmi26-a511.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
s = "".join(nb["cells"][20]["source"])
a = s.find("def pxm_merge")
b = s.find("\ndef ", a + 10)
if b < 0:
    b = len(s)
body = s[a:b]
print("body len", len(body))
print(body[1400:3400])
