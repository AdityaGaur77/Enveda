import json, re, sys, base64, lzma, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NB = r"C:\Users\adity\Downloads\Enveda\kaggle\p524\casmi26-p524.ipynb"
OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_up"
os.makedirs(OUT, exist_ok=True)
nb = json.load(open(NB, encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    m = re.search(r"\.b85decode\('(.*)'\)", s, re.S)
    if not m:
        continue
    blob = m.group(1)
    # blob runs to first apostrophe-paren; use the sha assert to trim: find "')" then back up
    j = blob.find("')")
    if j != -1:
        blob = blob[:j]
    try:
        body = lzma.decompress(base64.b85decode(blob)).decode("utf-8", "replace")
    except Exception as e:
        # greedy to last possible: try progressively
        body = None
        for cut in range(len(blob), 1000, -1):
            try:
                body = lzma.decompress(base64.b85decode(blob[:cut])).decode("utf-8", "replace")
                break
            except Exception:
                continue
        if body is None:
            print(i, "FAILED", e)
            continue
    p = os.path.join(OUT, f"cell{i:02d}.py")
    open(p, "w", encoding="utf-8").write(body)
    print(i, len(body), "->", p)
