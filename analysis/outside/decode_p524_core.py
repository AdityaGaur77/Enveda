import json, re, base64, lzma

nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))

# Decode cell 32 embedded dict: {'name': (sha, b85_lzma), ...}
s32 = "".join(nb["cells"][32]["source"])
pairs = re.findall(r"'([^']+)':\s*\('([0-9a-f]+)',\s*'([^']+)'\)", s32)
print("=== p524 cell 32 embedded files ===")
for name, sha, payload in pairs:
    data = lzma.decompress(base64.b85decode(payload)).decode("utf-8", errors="replace")
    print(f"  {name}: {len(data)} chars")
    if name in ("analog_core.py", "analog_fpnet.py"):
        print(f"--- {name} ---")
        print(data)
    elif name.endswith(".txt"):
        print(f"--- {name} head ---")
        print("\n".join(data.splitlines()[:35]))

# Check cell 7 MODULES keys
s7 = "".join(nb["cells"][7]["source"])
m = re.search(r"b85decode\('([^']+)'\)", s7)
if m:
    c7 = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", errors="replace")
    print(f"\n=== p524 cell 7 ({len(c7)} chars) ===")
    mods = re.findall(r"MODULES\['([^']+)'\]", c7)
    print("MODULES keys:", mods)
    # Also check what cells 8..31 do (configuration / upstream V66AG cells)
for ci in [2, 8, 9, 10, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]:
    sc = "".join(nb["cells"][ci]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", sc)
    if m:
        dec = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", errors="replace")
        head = " | ".join([l.strip() for l in dec.splitlines()[:4] if l.strip()])
        print(f"Cell {ci:2d} ({len(dec):5d}c): {head[:130]}")
    else:
        head = " | ".join([l.strip() for l in sc.splitlines()[:3] if l.strip()])
        print(f"Cell {ci:2d} raw ({len(sc):5d}c): {head[:130]}")
