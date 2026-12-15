import os
root = r'C:\Users\adity\Downloads\Enveda\ref_notebooks'
for r, d, fs in os.walk(root):
    for f in sorted(fs):
        p = os.path.join(r, f)
        print(f"{os.path.getsize(p):>12,}  {p}")
