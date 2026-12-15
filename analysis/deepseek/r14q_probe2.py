import json, os

base = r'C:\Users\adity\Downloads\Enveda\work\runlogs'
d = json.load(open(os.path.join(base, 'p531s', 'candidate_audit.json'), encoding='utf-8'))
print(json.dumps(d, indent=1)[:3000])
print()
for run in ['p531dp', 'p531dpt', 'p531dvt']:
    print('=====', run)
    dp = json.load(open(os.path.join(base, run, 'dp_audit.json'), encoding='utf-8'))
    print(json.dumps(dp, indent=1)[:2500])
    print()
