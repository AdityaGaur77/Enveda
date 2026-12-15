import glob
for pat in ['ext/*v3*', 'ext/*casmi26-v3*']:
    for p in sorted(glob.glob(pat)):
        print("DIR", p)
for p in sorted(glob.glob('ext/**/casmi/derive.py', recursive=True)):
    print("DERIVE", p)
for p in sorted(glob.glob('ext/**/casmi/engine.py', recursive=True)):
    print("ENGINE", p)
