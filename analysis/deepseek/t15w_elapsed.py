import os, json
base = r'C:\Users\adity\Downloads\Enveda\work'
rows = []
for dp, dn, fn in os.walk(base):
    for f in fn:
        if f.endswith('_audit.json') or f == 'frozen_run_info.json':
            p = os.path.join(dp, f)
            try:
                if os.path.getsize(p) > 20_000_000:
                    continue
                d = json.load(open(p, encoding='utf8', errors='replace'))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            el = d.get('elapsed_s')
            nm = d.get('n_ice_scored')
            if el is not None and isinstance(el, (int, float)) and el > 120:
                rows.append((el, p, d.get('status'), nm, d.get('n_v10_scored'), d.get('n_pos_fused'), d.get('n_neg_fused')))
rows.sort(reverse=True)
for r in rows[:40]:
    print(r)
print('n', len(rows))
