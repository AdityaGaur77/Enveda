import os, sys
d = sys.argv[1] if len(sys.argv) > 1 else '.'
for e in sorted(os.listdir(d)):
    p = os.path.join(d, e)
    print(('DIR ' if os.path.isdir(p) else f'{os.path.getsize(p):>9} '), e)
