import os, glob, sys
import pandas as pd
W = 'analysis/deepseek/work'
pats = ['r13*', 'r5_clean*', 'r5_*150*', 'r8*', 'r5x*', 'r5z*', '*tims*', 'v69*', 'web1208*', 'r5_bench*', 'r5p*']
seen = set()
for p in pats:
    for f in sorted(glob.glob(os.path.join(W, p))):
        if f in seen: continue
        seen.add(f)
        if os.path.isdir(f):
            print('DIR ', f, len(os.listdir(f)))
        else:
            print(f"{os.path.getsize(f):>11} {f}")
