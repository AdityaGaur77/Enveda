import glob
import os

ROOT = r"C:\Users\adity\Downloads\Enveda"
pats = [
    r"analysis\deepseek\work\big_depth*",
    r"analysis\deepseek\work\*depth*",
    r"analysis\deepseek\*big_depth*",
    r"work\big_depth*",
    r"analysis\deepseek\work\big_*",
]
for pat in pats:
    hits = glob.glob(os.path.join(ROOT, pat))
    if hits:
        print(f"== {pat}")
        for h in sorted(hits):
            try:
                print(f"   {os.path.getsize(h):>12} {h}")
            except OSError:
                pass
