import os
root = r"C:\Users\adity\Downloads\Enveda\ref_notebooks\1203"
for dirpath, dirnames, filenames in os.walk(root):
    rel = os.path.relpath(dirpath, root)
    for f in filenames:
        p = os.path.join(dirpath, f)
        print(rel, "|", f, "|", os.path.getsize(p))
