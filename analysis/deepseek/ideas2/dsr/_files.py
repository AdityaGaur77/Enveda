import glob, os, sys
sys.stdout.reconfigure(encoding='utf-8')
pats = ['data/*.parquet','work/*.parquet','work/**/*.parquet','*coconut*','**/*coconut*','**/*natural_product*','**/*pool*','**/*library*','**/*gnps*','**/*massbank*']
seen = set()
for p in pats:
    for f in glob.glob(p, recursive=True):
        if f in seen: continue
        seen.add(f)
        try:
            sz = os.path.getsize(f)/1e6
        except Exception:
            sz = -1
        print(f'{sz:9.1f} MB  {f}')
