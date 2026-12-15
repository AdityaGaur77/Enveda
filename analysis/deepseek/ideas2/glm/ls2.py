import os
root = r"C:\Users\adity\Downloads\Enveda"
for sub in ["ref_notebooks", "work"]:
    p = os.path.join(root, sub)
    if os.path.isdir(p):
        names = sorted(os.listdir(p))
        print(sub, len(names))
        for n in names:
            if "1203" in n or "arm" in n.lower() or "521" in n:
                print("  HIT:", n)
