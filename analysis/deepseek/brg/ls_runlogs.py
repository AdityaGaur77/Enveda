import os
base='work/runlogs'
for d in sorted(os.listdir(base)):
    p=os.path.join(base,d)
    if not os.path.isdir(p): continue
    ents=sorted(os.listdir(p))
    print('='*10, p, len(ents))
    for e in ents[:60]:
        q=os.path.join(p,e)
        print(('  DIR ' if os.path.isdir(q) else f'  {os.path.getsize(q):>9} '), e)
