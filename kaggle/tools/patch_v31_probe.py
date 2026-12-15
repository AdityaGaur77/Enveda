"""Add the FINAL_FILTER probe knob to nb_src/v31 (default 'none' = no change).

FINAL_FILTER keeps only one candidate type in every final list, to measure what that type earns on the leaderboard:
'train' (training-library structures), 'coconut' (pool structures not in train), 'pubchem' (PubChem-only channel),
'gen' (generated class-3 structures). Lists that become empty get 'CCO'.
"""
D = r'C:/Users/adity/Downloads/Enveda/kaggle/nb_src/v31/'


def patch(fn, old, new, count=1):
    s = open(D + fn, encoding='utf-8').read()
    assert s.count(old) == count, (fn, old[:70], s.count(old))
    open(D + fn, 'w', encoding='utf-8', newline='\n').write(s.replace(old, new))


patch('c02b.py', "    FINAL_POP_LAM=0.0,",
      "    FINAL_FILTER='none',              # probe: 'none' | 'train' | 'coconut' | 'pubchem' | 'gen'\n"
      "    FINAL_POP_LAM=0.0,")
# record generated keys per molecule (engine-1 candidates with pid < 0)
patch('c13.py', "    if POOLPOP_MU > 0 and len(scs) > 1:",
      "    GEN_KEYS[mid] = {k for k, p in zip(keys, pids_) if p < 0} if len(pids_) == len(keys) else set()   # before re-order\n"
      "    if POOLPOP_MU > 0 and len(scs) > 1:")
patch('c13.py', "BASE, n_err = {}, 0\n", "BASE, n_err = {}, 0\nGEN_KEYS = {}\n")
open(D + 'c19b.py', 'w', encoding='utf-8', newline='\n').write('''# v31 probe: keep one candidate type only (FINAL_FILTER); 'none' leaves submission.csv untouched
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
''')
print('probe knob added')
