"""Diff two embedded module files (default: the VT core of ours vs a ref notebook)."""
import difflib, os, sys

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work")
a_tag, b_tag = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("ours", "hbnothave")
name = sys.argv[3] if len(sys.argv) > 3 else "vt_core.py"
a = open(os.path.join(W, "vt_" + a_tag, name), encoding="utf-8").read().split("\n")
b = open(os.path.join(W, "vt_" + b_tag, name), encoding="utf-8").read().split("\n")
d = list(difflib.unified_diff(a, b, a_tag + "/" + name, b_tag + "/" + name, lineterm="", n=3))
print("diff lines:", len(d))
for ln in d[:400]:
    print(ln)
