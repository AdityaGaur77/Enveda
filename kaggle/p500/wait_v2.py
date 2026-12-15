import io, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
NAMES = ['vcat', 'vcatp', 'vcatw', 'vcat1', 'vcat3', 'formula', 'e180lib']
for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
    row = []
    for n in NAMES:
        kid = 'ditygr/casmi26-vt509-nist-' + n
        try:
            st = api.kernels_status(kid)
            s = st.get('status') if isinstance(st, dict) else str(st)
        except Exception as e:
            s = 'ERR'
        row.append('%s=%s' % (n, s))
    print(time.strftime('%H:%M:%S'), ' | '.join(row), flush=True)
    if all('COMPLETE' in r.split('=')[1] or 'ERROR' in r.split('=')[1] for r in row):
        break
    time.sleep(120)
