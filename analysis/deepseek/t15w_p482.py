import re, json
p = r'C:\Users\adity\Downloads\Enveda\work\klogs\p482-smoke\casmi26-p482-smoke.log'
txt = open(p, encoding='utf8', errors='replace').read()
print('chars', len(txt))
ts = [float(x) for x in re.findall(r'"time":([\d.]+)', txt)]
print('max stream time', max(ts) if ts else None, 'n events', len(ts))
for ln in txt.split('\n'):
    m = re.search(r'"time":([\d.]+),"data":"(.*)"\}?$', ln)
    if not m:
        continue
    t, d = float(m.group(1)), m.group(2)
    if re.search(r'CELL \d+ (START|DONE)|elapsed|E160|\[e160|budget|ICE meta|GL meta|PIPELINE', d):
        print(f'{t:10.1f}  {d[:180]}')
