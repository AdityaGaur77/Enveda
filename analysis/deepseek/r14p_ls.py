import os
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
for f in sorted(os.listdir(W)):
    if 'v69' in f or 'web1208' in f or 'r14p' in f:
        print(f, round(os.path.getsize(os.path.join(W, f))/1e6, 2), 'MB')
