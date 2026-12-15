import json, os
B = r'C:\Users\adity\Downloads\Enveda\work\runlogs\p531s'
for f in ['c2a_real_audit.json', 'e160_0524_strat_k1_6p_h1n1_audit.json', 'apex_extlib_audit.json']:
    print('===', f)
    print(json.dumps(json.load(open(os.path.join(B, f), encoding='utf-8')), indent=1)[:2000])
d = json.load(open(os.path.join(B, 'experiment_audit_factorial.json'), encoding='utf-8'))
print('=== factorial type', type(d))
if isinstance(d, dict):
    print('keys', list(d)[:30])
    for k in list(d)[:30]:
        v = d[k]
        print(' ', k, type(v).__name__, (len(v) if hasattr(v, '__len__') else ''), str(v)[:160])
