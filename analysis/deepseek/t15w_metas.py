import os, json, re
base = r'C:\Users\adity\Downloads\Enveda'
rows = []
for dp, dn, fn in os.walk(base):
    if '.git' in dp:
        continue
    for f in fn:
        if f in ('ice_out.json.meta.json', 'gl_out.json.meta.json') or (f.startswith('ice_') and f.endswith('.meta.json')):
            p = os.path.join(dp, f)
            try:
                d = json.load(open(p, encoding='utf8', errors='replace'))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            rows.append((f, p, d.get('device'), d.get('n_mols'), d.get('n_mols_scored'), d.get('n_cands'), d.get('n_scored'), d.get('n_pred'), d.get('t_load'), d.get('t_pred'), d.get('pred_per_s'), d.get('seconds'), d.get('status')))
for r in rows:
    print(r[0], '|', r[2], '| mols', r[3], 'scored', r[4], 'cands', r[5], 'nsc', r[6], 'npred', r[7], 'tload', r[8], 'tpred', r[9], 'pps', r[10], 'sec', r[11], r[12])
    print('    ', r[1])
print('n', len(rows))
