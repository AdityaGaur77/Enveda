import os, glob
base = r'C:\Users\adity\Downloads\Enveda'
for name in sorted(os.listdir(base)):
    p = os.path.join(base, name)
    print(('d' if os.path.isdir(p) else 'f'), name)
print('---')
for p in glob.glob(os.path.join(base, 'ext', '*')):
    print('EXT:', p)
for p in glob.glob(os.path.join(base, 'data', '*')):
    print('DATA:', p)
