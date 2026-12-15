# v33: training-library candidates whose own reference spectra do not match the query (library max-sim < TAU)
# are almost never the answer (enveda-np-examples: 1.2% of true class-1 molecules fall below 0.4). Move them behind
# the other candidates, keeping both groups in their current order.
if CFG['TRAIN_GATE_TAU'] > 0:
    _sub = pd.read_csv('submission.csv')
    _rows, _n_changed, _n_top = [], 0, 0
    for mid, s in zip(_sub.molecule_id, _sub.smiles):
        cur = [x for x in s.split(';') if x and x != 'CCO']
        ls = LIBSIM.get(mid, {})
        ok, bad = [], []
        for x in cur:
            k = chem.score_key(x)
            (bad if (k in ls and ls[k] < CFG['TRAIN_GATE_TAU']) else ok).append(x)
        new = ok + bad
        _n_changed += int(new != cur); _n_top += int(new[:1] != cur[:1])
        _rows.append((mid, ';'.join(new[:25]) if new else 'CCO'))
    _sub = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert _sub.molecule_id.is_unique and _sub.smiles.notna().all()
    _sub.to_csv('submission.csv', index=False)
    print('v33 train gate tau', CFG['TRAIN_GATE_TAU'], '| lists changed', _n_changed, '| top-1 changed', _n_top)
