import json, os
base = r'C:\Users\adity\AppData\Local\Temp\opencode\cpu_out'
for k in ['e180lib-cpu', 'fi-cpu', 'formula-cpu']:
    d = os.path.join(base, k)
    print('=' * 30, k)
    files = sorted(f for f in os.listdir(d) if f.endswith('.json'))
    print('json files:', files)
    for f in files:
        if f.endswith('_audit.json'):
            try:
                a = json.load(open(os.path.join(d, f), encoding='utf8'))
            except Exception as e:
                print(' ', f, 'unreadable', e)
                continue
            small = {kk: vv for kk, vv in a.items() if not isinstance(vv, (list, dict))}
            print(' ', f, json.dumps(small, default=str)[:900])
    logp = os.path.join(d, 'casmi26-vt509-nist-%s.log' % k)
    if os.path.exists(logp):
        log = open(logp, encoding='utf8', errors='replace').read()
        print(' log tail:', ' | '.join(log.strip().splitlines()[-8:])[:1200])
    sub = os.path.join(d, 'submission.csv')
    if os.path.exists(sub):
        lines = open(sub, encoding='utf8', errors='replace').read().splitlines()
        print(' submission rows', len(lines) - 1, '| header', lines[0][:60], '| row1 len', len(lines[1]))
