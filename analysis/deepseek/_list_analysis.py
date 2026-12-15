import os

root = r"C:\Users\adity\Downloads\Enveda\analysis"
skip_dirs = {"_p500", "_cells", "_frozen"}
for r, d, files in os.walk(root):
    d[:] = [x for x in d if x not in skip_dirs]
    for f in files:
        p = os.path.join(r, f)
        try:
            sz = os.path.getsize(p)
        except OSError:
            sz = -1
        print(f"{sz:>10} {p}")
