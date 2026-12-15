import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
for q in ('lotus natural products', 'npass natural products', 'coconut natural product structures'):
    print('=' * 12, q)
    try:
        res = api.dataset_list(search=q, page=1)
    except Exception as e:
        print('  err', repr(e)[:200]); continue
    for d in res[:8]:
        print('  ', getattr(d, 'ref', None), '|', getattr(d, 'totalBytes', None), '|', str(getattr(d, 'title', ''))[:70])
