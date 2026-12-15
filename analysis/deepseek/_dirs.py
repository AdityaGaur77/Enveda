import glob, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
for d in ['work/lb', 'work/out_base_v29', 'work/out_v71-s-vote03_v1', 'work/out_v64-s-mist2_v1', 'work/klogs']:
    p = os.path.join(R, d)
    print('==', d)
    if os.path.isdir(p):
        for f in sorted(os.listdir(p))[:25]:
            fp = os.path.join(p, f)
            print('   ', os.path.getsize(fp) if os.path.isfile(fp) else '<dir>', f)
    else:
        print('   missing')
