import glob, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
root = r'C:\Users\adity\Downloads\Enveda\ref_notebooks'
fs = [p for p in glob.glob(os.path.join(root, '**', '*'), recursive=True) if os.path.isfile(p)]
print('total files', len(fs))
csvs = [p for p in fs if p.lower().endswith(('.csv', '.parquet', '.json', '.npy'))]
print('data-ish', len(csvs))
for p in sorted(csvs):
    print(os.path.getsize(p), os.path.relpath(p, root))
