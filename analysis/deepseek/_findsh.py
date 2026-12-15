import os
import time

d = r"C:\Users\adity\.local\share\opencode\shell"
cands = []
for f in os.listdir(d):
    fp = os.path.join(d, f)
    try:
        mt = os.path.getmtime(fp)
        sz = os.path.getsize(fp)
    except OSError:
        continue
    if time.time() - mt < 7200:
        cands.append((mt, sz, fp))
for mt, sz, fp in sorted(cands)[-8:]:
    print(sz, time.strftime("%H:%M:%S", time.localtime(mt)), fp)
