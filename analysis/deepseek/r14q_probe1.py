import json, os, glob

base = r'C:\Users\adity\Downloads\Enveda\work\runlogs'
for run in ['p531s', 'p531dp', 'p531dpt', 'p531dvt']:
    d = os.path.join(base, run)
    print('===', run)
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        print('  %8d  %s' % (os.path.getsize(p), f))
    print()
p = os.path.join(base, 'p531s', 'candidate_audit.json')
d = json.load(open(p, encoding='utf-8'))
print('candidate_audit type', type(d))
if isinstance(d, dict):
    print('keys', list(d)[:40])
    for k in list(d)[:5]:
        print(k, str(d[k])[:300])
