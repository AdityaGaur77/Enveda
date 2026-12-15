import re, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\casmi26-p524.log'
txt = open(p, encoding='utf8', errors='replace').read()
ts = [float(x) for x in re.findall(r'"time":([\d.]+)', txt)]
print('max stream time', max(ts) if ts else None, 'n', len(ts))
for ln in txt.split('\n'):
    m = re.search(r'"time":([\d.]+),"data":"(.*)"\}?$', ln)
    if not m:
        continue
    t, d = float(m.group(1)), m.group(2)
    if re.search(r'CELL \d+ (START|DONE)|ICE meta|GL meta|\[ice |\[gl |budget|elapsed|PIPELINE|audit', d, re.I):
        print(f'{t:9.1f}  {d[:260]}')
