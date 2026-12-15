import os
root = r'C:\Users\adity\Downloads\Enveda'
for sub in ('ext', 'work', 'kaggle', 'analysis'):
    p = os.path.join(root, sub)
    if os.path.isdir(p):
        entries = sorted(os.listdir(p))
        print(f'== {sub} ({len(entries)}) ==')
        for e in entries:
            print('  ' + e)
    else:
        print(f'== {sub}: MISSING ==')
