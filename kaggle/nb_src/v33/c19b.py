# v31 probe: keep one candidate type only (FINAL_FILTER); 'none' leaves submission.csv untouched
if CFG['FINAL_FILTER'] != 'none':
    _pm = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key', 'train_sid'])
    _is_train = dict(zip(_pm.key.values, _pm.train_sid.values >= 0))
    _pc_keys = {m: set(p.get('pc_keys', [])) for m, p in (PC.items() if isinstance(PC, dict) else [])}
    def _ctype(mid, k):
        if k in GEN_KEYS.get(mid, set()):
            return 'gen'
        if k in _is_train:
            return 'train' if _is_train[k] else 'coconut'
        if k in _pc_keys.get(mid, set()):
            return 'pubchem'
        return 'other'
    _sub = pd.read_csv('submission.csv')
    _rows, _cnt = [], {}
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        keep = []
        for x in s.split(';'):
            k = chem.score_key(x) if x and x != 'CCO' else None
            t = _ctype(mid, k) if k else 'none'
            _cnt[t] = _cnt.get(t, 0) + 1
            if t == CFG['FINAL_FILTER']:
                keep.append(x)
        _rows.append((mid, ';'.join(keep[:25]) if keep else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    _sub.to_csv('submission.csv', index=False)
    print('FINAL_FILTER', CFG['FINAL_FILTER'], '| candidate types in the unfiltered lists:', _cnt,
          '| molecules with a non-empty list:', int((_sub.smiles != 'CCO').sum()))
