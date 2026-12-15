import os
import json

ROOT = r"C:\Users\adity\Downloads\Enveda"

def walk(rel, max_files=400):
    p = os.path.join(ROOT, rel)
    if not os.path.isdir(p):
        print(f"MISSING DIR: {rel}")
        return
    n = 0
    for r, d, files in os.walk(p):
        d[:] = [x for x in d if x not in ("__pycache__",)][:50]
        for f in files:
            fp = os.path.join(r, f)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                sz = -1
            print(f"{sz:>12} {os.path.relpath(fp, ROOT)}")
            n += 1
            if n >= max_files:
                print("  ... truncated")
                return

print("== work/isobench ==")
walk("work/isobench", 60)
print("\n== work/class3 ==")
walk("work/class3", 40)
print("\n== ext (dirs only) ==")
ext = os.path.join(ROOT, "ext")
if os.path.isdir(ext):
    for d in sorted(os.listdir(ext)):
        print("  ", d)
print("\n== any vt npy/csv under repo (top hits) ==")
hits = 0
for r, d, files in os.walk(ROOT):
    d[:] = [x for x in d if x not in ("__pycache__", ".git", "node_modules") and "numba_cache" not in x][:60]
    for f in files:
        fl = f.lower()
        if ("vt" in fl and (fl.endswith(".npy") or fl.endswith(".npz") or fl.endswith(".parquet") or fl.endswith(".json"))) or "vt0" in fl or "vtlp" in fl:
            fp = os.path.join(r, f)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                sz = -1
            print(f"{sz:>12} {os.path.relpath(fp, ROOT)}")
            hits += 1
            if hits > 60:
                break
    if hits > 60:
        break
print("\n== ref_notebooks ==")
rn = os.path.join(ROOT, "ref_notebooks")
for f in sorted(os.listdir(rn)):
    print("  ", f)
