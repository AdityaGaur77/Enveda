import os
root = r"C:\Users\adity\Downloads\Enveda"
for name in sorted(os.listdir(root)):
    p = os.path.join(root, name)
    tag = "D" if os.path.isdir(p) else "F"
    print(tag, name)
print("--- data?")
for sub in ["data", "work", "work/out_v69-fair0", "work/r1bench"]:
    p = os.path.join(root, sub)
    if os.path.isdir(p):
        print("DIR", sub, "->", sorted(os.listdir(p))[:40])
    else:
        print("MISSING", sub)
