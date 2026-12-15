"""Extract code cells + embedded module sources for inspection (under analysis/deepseek/work)."""
import base64, json, os, re, sys, zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "analysis", "deepseek", "work")
os.makedirs(OUT, exist_ok=True)

def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    out = []
    for i, c in enumerate(nb["cells"]):
        s = c.get("source", "")
        if isinstance(s, list):
            s = "".join(s)
        out.append((i, c.get("cell_type"), s))
    return out

OURS = os.path.join(ROOT, "kaggle", "a511-nist", "casmi26-a511-nist.ipynb")
cs = cells(OURS)
with open(os.path.join(OUT, "ours_cells.py"), "w", encoding="utf-8", newline="\n") as f:
    for i, t, s in cs:
        if t == "code":
            f.write("\n\n#### ===== OURS CELL %d =====\n" % i)
            f.write(s)
print("ours cells written")

# decode _VT_FILES blobs from every unique notebook (and ours) into work/vt_<tag>/
def vt_files_from_text(txt, tag):
    got = 0
    d = os.path.join(OUT, "vt_" + tag)
    os.makedirs(d, exist_ok=True)
    # base64 _VT_FILES dict
    m = re.search(r"_VT_FILES\s*=\s*\{(.*?)\n\}", txt, re.S)
    if m:
        for name, b64 in re.findall(r"'([\w.]+\.py)'\s*:\s*'([A-Za-z0-9+/=]{200,})'", m.group(1)):
            raw = base64.b64decode(b64 + "=" * (-len(b64) % 4))
            data = None
            for wbits in (15, -15, 47, 31):
                try:
                    data = zlib.decompress(raw, wbits); break
                except Exception:
                    data = None
            if data is None:
                data = raw
            open(os.path.join(d, name), "wb").write(data)
            got += 1
    # plain-source _VT_FILES dict: 'vt_core.py': VT_CORE_PY
    for name, var in re.findall(r"'([\w.]+\.py)'\s*:\s*(VT_[A-Z_]+)", txt):
        mm = re.search(r"^%s\s*=\s*(?:r?)('''|\"\"\"|'|\")(.*?)\1" % var, txt, re.S | re.M)
        if mm:
            open(os.path.join(d, name), "w", encoding="utf-8", newline="\n").write(mm.group(2))
            got += 1
    return got

paths = {
    "ours": OURS,
    "hbnothave": os.path.join(ROOT, "ref_notebooks", "new1130", "hbnothave_casmi26-vt520-route", "casmi26-vt520-route.ipynb"),
    "rishabh": None, "jtheyogi": None, "mohit": None, "listenj": None,
}
import glob
for tag in ("rishabh", "jtheyogi", "mohit", "listenj"):
    hits = glob.glob(os.path.join(ROOT, "ref_notebooks", "new1130", tag + "*", "*.ipynb"))
    paths[tag] = hits[0]
for tag, p in paths.items():
    txt = "\n".join(s for _, t, s in cells(p) if t == "code")
    n = vt_files_from_text(txt, tag)
    print("%-10s vt files extracted: %d" % (tag, n))
