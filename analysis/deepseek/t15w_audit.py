import json, os
for p in [r'C:\Users\adity\Downloads\Enveda\work\runlogs\p531nl\e160_0524_strat_k1_6p_h1n1_audit.json',
          r'C:\Users\adity\Downloads\Enveda\work\runlogs\p531s\e160_0524_strat_k1_6p_h1n1_audit.json',
          r'C:\Users\adity\Downloads\Enveda\work\runlogs\p524ice\e160_0524_strat_k1_6p_h1n1_audit.json']:
    d = json.load(open(p, encoding='utf8'))
    print(os.path.dirname(p))
    for k, v in d.items():
        print('   ', k, v)
