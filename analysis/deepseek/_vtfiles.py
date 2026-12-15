"""Decode every base64 .py blob in a notebook (the _VT_FILES dict of the VT cell)."""
import base64, glob, json, os, re, zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "analysis", "deepseek", "work")


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    for c in nb["cells"]:
        s = c.get("source", "")
        if isinstance(s, list):
            s = "".join(s)
        if c.get("cell_type") == "code":
            yield s


def decode(b64):
    raw = base64.b64decode(b64 + "=" * (-len(b64) % 4))
    for wbits in (15, -15, 47, 31):
        try:
            return zlib.decompress(raw, wbits)
        except Exception:
            pass
    return raw


paths = {"ours": os.path.join(ROOT, "kaggle", "a511-nist", "casmi26-a511-nist.ipynb")}
for tag in ("hbnothave", "rishabh", "jtheyogi", "mohit", "listenj", "mraz1006"):
    hits = glob.glob(os.path.join(ROOT, "ref_notebooks", "new1130", tag + "*", "*.ipynb"))
    if hits:
        paths[tag] = hits[0]

for tag, p in sorted(paths.items()):
    d = os.path.join(OUT, "vt_" + tag)
    os.makedirs(d, exist_ok=True)
    n = 0
    for src in cells(p):
        for name, b64 in re.findall(r"'([\w.]+\.py)'\s*:\s*'([A-Za-z0-9+/=]{300,})'", src):
            open(os.path.join(d, name), "wb").write(decode(b64))
            n += 1
        for name, var in re.findall(r"'([\w.]+\.py)'\s*:\s*(VT_[A-Z_]+)", src):
            m = re.search(r"^%s\s*=\s*(?:r?)('''|\"\"\"|'|\")(.*)\1\s*$" % var, src, re.S | re.M)
            if m:
                open(os.path.join(d, name), "w", encoding="utf-8", newline="\n").write(m.group(2))
                n += 1
    sizes = {f: os.path.getsize(os.path.join(d, f)) for f in sorted(os.listdir(d))}
    print("%-10s %d files %s" % (tag, n, sizes))
