import glob, os
R = r'C:\Users\adity\Downloads\Enveda\ext'
for f in sorted(glob.glob(os.path.join(R, 'jnliang__*', '*.py'))):
    print(f"{os.path.getsize(f)/1024:8.1f} KB  {os.path.relpath(f, R)}")
