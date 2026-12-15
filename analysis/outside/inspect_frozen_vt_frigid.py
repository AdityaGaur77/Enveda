import json, re, base64, zlib, lzma, glob

fnb = json.load(open("analysis/deepseek/work/an_xaudit_frozen_0465.ipynb", encoding="utf-8"))
print(f"=== frozen_0465 ({len(fnb['cells'])} cells) ===")
for i, c in enumerate(fnb["cells"]):
    if c["cell_type"] != "code": continue
    src = "".join(c["source"])
    hits = [l.strip()[:110] for l in src.splitlines() if any(w in l for w in ["fpnet", "ranker", "dreams", "v4b", "v3", "prvsiyan", "Engine", "extlib", "full1"])]
    if hits:
        print(f"  fcell {i:2d}: {hits[:5]}")

# Check VT cell 34 runner: does it run on all molecules or skip strat?
nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
s34 = "".join(nb["cells"][34]["source"])
dec34 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", s34).group(1))).decode("utf-8", errors="replace")
print("\n=== VT cell 34 _vt_overlay ===")
idx = dec34.find("def _vt_overlay")
print(dec34[idx:idx+3500])

# Check p492-frigid and p492-frigid-probe
for p in sorted(glob.glob("kaggle/p492-frigid*/*.py")):
    print(f"\n=== {p} ===")
    print(open(p, encoding="utf-8").read()[:2000])
