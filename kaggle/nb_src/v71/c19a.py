# v32: the clean pool channel as a third reciprocal-rank vote on the final list (POOLCH_BETA > 0),
# or as the whole submission (FINAL_SOURCE == 'poolch', a probe). Default: no change.
if (CFG['FINAL_SOURCE'] == 'poolch' or CFG['POOLCH_BETA'] > 0) and POOLCH:
    _sub = pd.read_csv('submission.csv')
    _rows, _n_top = [], 0
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        cur = [x for x in s.split(';') if x and x != 'CCO']
        pch = POOLCH.get(str(mid))
        if not pch:
            new = cur
        elif CFG['FINAL_SOURCE'] == 'poolch':
            new = list(pch['smiles'][:25])
        else:
            sc, smi_of = {}, {}
            for r, x in enumerate(cur, 1):
                k = chem.score_key(x) or x
                sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, x)
            for r, x in enumerate(pch['smiles'], 1):
                k = chem.score_key(x) or x
                sc[k] = sc.get(k, 0.0) + CFG['POOLCH_BETA'] / (KRR + r); smi_of.setdefault(k, x)
            new = [smi_of[k] for k in sorted(sc, key=lambda k: -sc[k])[:25]]
        _n_top += int(new[:1] != cur[:1])
        _rows.append((mid, ';'.join(new[:25]) if new else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    assert _sub.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    _sub.to_csv('submission.csv', index=False)
    print('v32 pool channel applied: source', CFG['FINAL_SOURCE'], 'beta', CFG['POOLCH_BETA'], '| top-1 changed', _n_top)
