import glob, os, json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
pats = ['kaggle/**/*audit*.json', 'work/**/*audit*.json', 'work/**/vt_lists.json', 'kaggle/**/vt_lists.json']
seen = []
for p in pats:
    seen += glob.glob(os.path.join(R, p), recursive=True)
seen = sorted(set(seen))
print(len(seen))
for p in seen:
    print(os.path.getsize(p), os.path.relpath(p, R))
