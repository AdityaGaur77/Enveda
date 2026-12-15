import os, json
roots = []
for dp, dn, fn in os.walk('work'):
    for f in fn:
        if ('ice_out' in f or 'gl_out' in f) and f.endswith('.json'):
            p = os.path.join(dp, f)
            roots.append(p)
print(len(roots))
for p in roots:
    print(p)
    try:
        d = json.load(open(p, encoding='utf8'))
        if isinstance(d, dict):
            print('   ', {k: d[k] for k in d if k in ('status','n_mols','n_mols_scored','n_mols_covered','n_cands','n_scored','n_pred','t_load','t_pred','pred_per_s','seconds','device','budget_s')})
    except Exception as e:
        print('   err', e)
