import json, re, base64, lzma, os

nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))

# 1. Inspect Cell 34 (VT) fully
s34 = "".join(nb["cells"][34]["source"])
dec34 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", s34).group(1))).decode("utf-8", errors="replace")
print(f"=== CELL 34 ({len(dec34)}c) ===")
print(dec34[:3500])

# 2. Check all stages 14..25 in p524 (headers & key knobs)
for ci in [10, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]:
    sc = "".join(nb["cells"][ci]["source"])
    m = re.search(r"b85decode\('([^']+)'\)", sc)
    txt = lzma.decompress(base64.b85decode(m.group(1))).decode("utf-8", errors="replace") if m else sc
    lines = [l for l in txt.splitlines() if l.strip()]
    print(f"\n--- CELL {ci} ({len(txt)}c) ---")
    for l in lines[:12]:
        print(" ", l[:120])

# 3. Inspect fe_v4/fams docstrings/functions
fams_dir = "ext/ahmedberatozer__casmi26-v4b-models/code/fe_v4/fams"
for fn in sorted(os.listdir(fams_dir)):
    if not fn.endswith(".py") or fn == "__init__.py": continue
    txt = open(os.path.join(fams_dir, fn), encoding="utf-8", errors="ignore").read()
    print(f"\n=== fe_v4/fams/{fn} ({len(txt)}c) ===")
    print("\n".join(txt.splitlines()[:35]))
