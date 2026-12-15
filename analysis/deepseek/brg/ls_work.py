import os, glob
for d in ['analysis/deepseek/work', 'analysis/deepseek/r5bench']:
    print('='*30, d)
    if not os.path.isdir(d):
        print('missing'); continue
    ents = sorted(os.listdir(d))
    print(len(ents), 'entries')
    for e in ents[:200]:
        p = os.path.join(d, e)
        if os.path.isdir(p):
            print('  DIR', e, len(os.listdir(p)))
        else:
            print(f"  {os.path.getsize(p):>10} {e}")
