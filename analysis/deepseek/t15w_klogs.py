import os, json
base = r'C:\Users\adity\Downloads\Enveda\work\klogs'
for d in sorted(os.listdir(base)):
    p = os.path.join(base, d)
    if not os.path.isdir(p):
        continue
    fs = os.listdir(p)
    print(d, fs[:14])
