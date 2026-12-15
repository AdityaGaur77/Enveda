# v45: final list clean-up (public v44 idea): drop unparsable SMILES and later duplicates of the same score key,
# keep the order, never return an empty list. FINAL_CLEAN = 0 leaves submission.csv untouched.
if CFG['FINAL_CLEAN']:
    from rdkit import Chem as _VC
    _sub = pd.read_csv('submission.csv')
    _rows, _n_bad, _n_dup = [], 0, 0
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        out, seen = [], set()
        for x in str(s).split(';'):
            x = x.strip()
            if not x:
                continue
            k = chem.score_key(x) if _VC.MolFromSmiles(x) is not None else None
            if k is None:
                _n_bad += 1
                continue
            if k in seen:
                _n_dup += 1
                continue
            seen.add(k); out.append(x)
            if len(out) == 25:
                break
        _rows.append((mid, ';'.join(out) if out else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    assert _sub.smiles.str.split(';').map(len).between(1, 25).all()
    _sub.to_csv('submission.csv', index=False)
    print('FINAL_CLEAN: dropped unparsable', _n_bad, '| duplicate keys', _n_dup)
