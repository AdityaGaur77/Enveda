import json, re, base64, lzma, glob

# 1. Compare kaggle/p524, p524sp, p524ga, p521
for kd in sorted(glob.glob("kaggle/p52*/*.ipynb")):
    nb = json.load(open(kd, encoding="utf-8"))
    print(f"=== {kd} ({len(nb['cells'])} cells) ===")
    for i, c in enumerate(nb["cells"]):
        s = "".join(c["source"])
        first = [l for l in s.splitlines() if l.strip()]
        h = first[0][:95] if first else ""
        if i >= len(nb["cells"]) - 10 or "p524" not in kd:
            print(f"  {i:2d} [{c['cell_type']:4s}] ({len(s):6d}c): {h}")

# 2. Decode p524 cell 7 and cell 32 to see what's inside V66AG and analog_core
nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
for idx in [7, 32]:
    s = "".join(nb["cells"][idx]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", s)
    if m:
        raw = lzma.decompress(base64.b85decode(m.group(1)))
        print(f"\n=== p524 cell {idx} decoded ({len(raw)} bytes) ===")
        try:
            txt = raw.decode("utf-8")
            print(txt[:3000])
        except UnicodeDecodeError:
            print("Binary/archive payload, first 200 bytes:", raw[:200])
    else:
        print(f"\n=== p524 cell {idx} raw (no single b85) ===")
        print(s[:2500])
