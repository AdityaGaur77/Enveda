import io, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()

NAMES = ['vcat', 'vcatp', 'vcatw', 'vcat1', 'vcat3', 'formula', 'e180lib', 'fi', 'shuf']
for n in NAMES:
    for suffix in ('', '-cpu'):
        kid = 'ditygr/casmi26-vt509-nist-%s%s' % (n, suffix)
        try:
            st = api.kernels_status(kid)
            print(f'{kid:45} {st.get("status") if isinstance(st, dict) else st}')
        except Exception as e:
            print(f'{kid:45} ERR {repr(e)[:120]}')
