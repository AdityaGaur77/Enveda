import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
for ref in ('qwertykeypadapple/casmi26-lotus-candidates',
            'n10705013/casmi26-union-pool',
            'andribas404/enveda-casmi26-k2-pool',
            'pri2si17/coconut-natural-products-2026-09'):
    print('=' * 14, ref)
    try:
        fs = api.dataset_list_files(ref).files
        for f in fs[:25]:
            print(f'   {f.name:60} {getattr(f, "totalBytes", getattr(f, "size", None))}')
        print('   n files', len(fs))
    except Exception as e:
        print('   err', repr(e)[:200])
