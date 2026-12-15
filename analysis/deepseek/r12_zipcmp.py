"""Is the LOCAL data/train.parquet the same file as the one inside the official competition zip?

If they differ, the "400/400 exact train copy" may be an artefact of how the local train file was built.
"""
import pathlib, zipfile, hashlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / 'data'

for f in ('train.parquet', 'test.parquet', 'sample_submission.csv'):
    p = D / f
    print(f'local {f}: {p.stat().st_size:,} bytes')

z = D / 'enveda-CASMI26-molecule-id-mass-spectra.zip'
with zipfile.ZipFile(z) as zf:
    for i in zf.infolist():
        print(f'zip  {i.filename}: {i.file_size:,} bytes (compressed {i.compress_size:,})')
        if i.filename == 'train.parquet':
            # crc + size of the first 64 MiB for a cheap identity check
            with zf.open(i) as f:
                head = f.read(64 << 20)
            lp = D / 'train.parquet'
            with lp.open('rb') as f:
                lhead = f.read(64 << 20)
            print('   first 64 MiB md5 zip :', hashlib.md5(head).hexdigest())
            print('   first 64 MiB md5 local:', hashlib.md5(lhead).hexdigest())
            print('   identical head:', head == lhead)
        if i.filename == 'test.parquet':
            with zf.open(i) as f:
                head = f.read(64 << 20)
            lp = D / 'test.parquet'
            with lp.open('rb') as f:
                lhead = f.read(64 << 20)
            print('   test head identical:', head == lhead)
