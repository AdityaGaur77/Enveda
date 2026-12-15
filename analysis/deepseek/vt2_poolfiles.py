import glob, os
d = r"C:\Users\adity\Downloads\Enveda\ext\ahmedberatozer__casmi26-v2-pool"
for p in sorted(glob.glob(os.path.join(d, "*"))):
    print(os.path.basename(p), os.path.getsize(p))
