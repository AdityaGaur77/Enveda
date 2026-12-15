import os, sys
for f in sys.argv[1:]:
    try:
        n = sum(1 for _ in open(f, encoding='utf-8', errors='replace'))
        print(f, os.path.getsize(f), n)
    except Exception as e:
        print(f, 'ERR', e)
