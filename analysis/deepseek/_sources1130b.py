"""Dump notebook metadata keys and any /kaggle/input path literals that reference datasets."""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

paths = {"ours": os.path.join(ROOT, "kaggle", "a511-nist", "casmi26-a511-nist.ipynb")}
for tag in ("hbnothave", "rishabh", "jtheyogi"):
    paths[tag] = glob.glob(os.path.join(ROOT, "ref_notebooks", "new1130", tag + "*", "*.ipynb"))[0]

for tag, p in paths.items():
    nb = json.load(open(p, encoding="utf-8"))
    md = nb.get("metadata", {})
    print("=" * 70)
    print(tag, "metadata keys:", sorted(md.keys()))
    for k, v in md.items():
        if isinstance(v, dict):
            print("  ", k, "->", sorted(v.keys()))
    txt = "\n".join("".join(c.get("source", "")) for c in nb["cells"])
    hits = sorted(set(re.findall(r"/kaggle/input/[\w./-]{0,60}", txt)))
    print("  input paths:", len(hits))
    for h in hits[:40]:
        print("    ", h)
    for slug in sorted(set(re.findall(r"\b(?:[a-z0-9-]+)/(?:casmi26[\w-]*|quantum[\w-]*|linalg[\w-]*)", txt))):
        print("   slug:", slug)
