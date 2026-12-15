import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
for q in ('lotus natural products', 'npass', 'npss structures', 'coconut natural product'):
    print('=' * 12, q)
    try:
        res = api.datasets_list(search=q, page=1)
    except Exception as e:
        print('  err', repr(e)[:200]); continue
    for d in res[:8]:
        print(f"  {d.get('ref'):55} {str(d.get('totalBytes')):>12}  {str(d.get('title'))[:60]}")
