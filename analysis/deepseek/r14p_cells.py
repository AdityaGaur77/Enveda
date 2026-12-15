import os, re
D = r'C:\Users\adity\Downloads\Enveda\analysis\outside\p531s_decoded'
want = ['cell_%02d' % i for i in range(26, 39)]
for f in sorted(os.listdir(D)):
    if not f.endswith('.py'):
        continue
    if not any(f.startswith(w) for w in want):
        continue
    lines = open(os.path.join(D, f), encoding='utf-8', errors='replace').read().splitlines()
    print('=====', f, len(lines), 'lines')
    for L in lines[:5]:
        print('   ', L[:150])
