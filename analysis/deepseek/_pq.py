import glob, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
pats = ['work/**/*.parquet', 'analysis/**/*.parquet', 'kaggle/**/*.parquet']
fs = []
for p in pats:
    fs += glob.glob(os.path.join(R, p), recursive=True)
fs = sorted(set(fs))
print(len(fs))
for p in fs:
    print('%10d %s' % (os.path.getsize(p), os.path.relpath(p, R)))
