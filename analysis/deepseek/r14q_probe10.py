import json, os, glob
R = r'C:\Users\adity\Downloads\Enveda\work\runlogs'
for d in ['p531s', 'p531dp', 'p531dpt', 'p531dvt', 'p531co2']:
    print('='*20, d)
    for p in sorted(glob.glob(os.path.join(R, d, '*.json'))):
        try:
            j = json.load(open(p, encoding='utf-8'))
        except Exception as e:
            print(' ', os.path.basename(p), 'ERR', e); continue
        b = os.path.basename(p)
        if isinstance(j, dict):
            keys = list(j.keys())
            keep = {k: j[k] for k in keys if not isinstance(j[k], (list, dict)) or k in ('stats', 'overlap')}
            s = json.dumps(keep, default=str)
            if len(s) > 600:
                s = s[:600] + '...'
            print(' ', b, s)
        else:
            print(' ', b, type(j).__name__, len(j))
