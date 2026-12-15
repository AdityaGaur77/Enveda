import os, glob
for pat in ('data/*.parquet', '**/test.parquet'):
    hits = glob.glob(pat, recursive=True)
    print(pat, len(hits))
    for h in hits[:10]:
        print('  ', h, os.path.getsize(h))
