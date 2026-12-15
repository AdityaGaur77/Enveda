import glob, os, sys, io, csv
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
subs = sorted(glob.glob(os.path.join(R, 'work', '**', 'submission*.csv'), recursive=True))
print('submission csvs:', len(subs))
for p in subs:
    print(os.path.getsize(p), os.path.relpath(p, R))
print()
lb = os.path.join(R, 'work', 'lb', 'enveda-CASMI26-molecule-id-mass-spectra-publicleaderboard-2026-10-03T01_39_12.csv')
with open(lb, encoding='utf-8', errors='replace') as f:
    rows = list(csv.reader(f))
print('lb rows', len(rows), 'cols', rows[0])
for r in rows[1:6]:
    print(r)
print('...')
print('top', rows[1] if len(rows) > 1 else None)
