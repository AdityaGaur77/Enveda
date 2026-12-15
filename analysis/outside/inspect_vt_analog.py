import json, base64, lzma

nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))

print("=== CELL 33 (ANALOG) ===")
print("".join(nb["cells"][33]["source"]))

print("\n=== CELL 35 (VT x ANALOG) ===")
print("".join(nb["cells"][35]["source"]))

# Decode cell 34 (VT) if b85+lzma
s34 = "".join(nb["cells"][34]["source"])
import re
m = re.search(r"b85decode\('([^']+)'\)", s34)
if m:
    dec = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", errors="replace")
    print(f"\n=== CELL 34 DECODED ({len(dec)} chars) ===")
    print(dec[:4000])
    print("\n--- TAIL OF CELL 34 ---")
    print(dec[-2500:])
