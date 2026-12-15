import os, glob, json, sys

fs = sorted(glob.glob('work/out_gnet/*.json'))
print(len(fs), 'json files')
for f in fs:
    print(f"{os.path.getsize(f):>12}  {f}")
