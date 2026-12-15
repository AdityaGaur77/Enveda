import io, json, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()

OUT = r'C:\Users\adity\AppData\Local\Temp\opencode\kout'
NAMES = ['vcat', 'vcatp', 'vcat3', 'formula', 'e180lib', 'shuf', 'vcat-cpu', 'vcat3-cpu']
for n in NAMES:
    kid = 'ditygr/casmi26-vt509-nist-' + n
    dst = os.path.join(OUT, n)
    os.makedirs(dst, exist_ok=True)
    try:
        api.kernels_output(kid, path=dst, quiet=True)
    except Exception as e:
        print(f'{n:12} OUTPUT ERR {repr(e)[:160]}')
        continue
    files = []
    for root, _, fs in os.walk(dst):
        for f in fs:
            p = os.path.join(root, f)
            files.append((os.path.getsize(p), os.path.relpath(p, dst)))
    files.sort(reverse=True)
    print(f'== {n}: {len(files)} files')
    for sz, f in files[:25]:
        print(f'   {sz / 1024:9.1f} KB  {f}')
