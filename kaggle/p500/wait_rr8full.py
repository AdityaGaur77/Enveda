import io, json, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
KID = 'ditygr/casmi26-vt509-nist-rr8full'
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 45):
    try:
        st = api.kernels_status(KID)
        d = st.to_dict() if hasattr(st, 'to_dict') else dict(st)
        s = d.get('status') or 'UNKNOWN'
        fm = (d.get('failureMessage') or '')[:300]
    except Exception as e:
        s, fm = 'ERR', repr(e)[:120]
    print(time.strftime('%H:%M:%S'), s, fm, flush=True)
    if s in ('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'):
        break
    time.sleep(60)
