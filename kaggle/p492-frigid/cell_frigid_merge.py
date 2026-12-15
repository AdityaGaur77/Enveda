# ===== FRIGID + fine-tuned MIST: merge into the final submission (rank 2 only, gated) =====
# Waits for the runner at most until FRIGID_DEADLINE + FR_WAIT_PAD, then for each list with a FRIGID result:
# the top FRIGID candidate goes to rank FR_RANK when Tanimoto(predicted fp, candidate fp) >= FR_GATE, it has
# <= FR_MAX_HEAVY heavy atoms, the list's library match is < FR_LIB_GATE and it is not already at rank 1 or 2;
# inserted when absent (the 25th entry drops out), moved up when it sits lower. Rank 1 is never changed.
# Identity = InChIKey first block. Any error -> submission unchanged.
FR_GATE = 0.7
FR_RANK = 2
FR_MAX_HEAVY = 30
FR_LIB_GATE = 0.9
FR_WAIT_PAD = 120
import time as _fr_t
FRIGID_STATS = dict(attempted=0, generated=0, inserted=0, moved=0, kept=0)
try:
    from rdkit import Chem as _fr_Chem
    _p = globals().get('FRIGID_PROC')
    if _p is not None:
        while _p.poll() is None and _fr_t.time() < FRIGID_DEADLINE + FR_WAIT_PAD:
            _fr_t.sleep(10)
        if _p.poll() is None:
            _p.kill()
    _fr_out = globals().get('FRIGID_OUT', ROOT / 'frigid_ft.jsonl')
    _fr = {}
    if _fr_out.exists():
        for _l in _fr_out.read_text().splitlines():
            try:
                _r = json.loads(_l); _fr[str(_r['molecule_id'])] = _r
            except Exception:   # a line cut by the kill
                pass

    def _fr_key(s):
        m = _fr_Chem.MolFromSmiles(s) if s else None
        return _fr_Chem.MolToInchiKey(m)[:14] if m is not None else None

    _lib = globals().get('LIB_MAX') or {}
    _sp = ROOT / 'submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    FRIGID_STATS['attempted'] = len(_fr)
    FRIGID_STATS['generated'] = sum(bool(r.get('preds')) for r in _fr.values())
    _new = []
    for _m, _s in zip(_sub.molecule_id, _sub.smiles):
        _lst = _s.split(';'); _r = _fr.get(str(_m))
        if _r and _r.get('preds'):
            _c, _sim = _r['preds'][0][0], float(_r['preds'][0][1])
            _mc = _fr_Chem.MolFromSmiles(_c)
            _k = _fr_key(_c); _keys = [_fr_key(x) for x in _lst]
            if (_k is None or _sim < FR_GATE or _mc.GetNumHeavyAtoms() > FR_MAX_HEAVY
                    or float(_lib.get(str(_m), 0.0)) >= FR_LIB_GATE or _k in _keys[:FR_RANK]):
                FRIGID_STATS['kept'] += 1
            else:
                if _k in _keys:
                    _lst.pop(_keys.index(_k)); FRIGID_STATS['moved'] += 1
                else:
                    _lst = _lst[:24]; FRIGID_STATS['inserted'] += 1
                _lst.insert(FR_RANK - 1, _c)
        _new.append(';'.join(_lst))
    _out = _sub.assign(smiles=_new)
    _n = _out.smiles.str.split(';')
    assert _out.molecule_id.tolist() == _sub.molecule_id.tolist()
    assert _n.map(len).between(1, 25).all() and _n.map(lambda a: all(x.strip() for x in a)).all()
    assert (_n.str[0] == _sub.smiles.str.split(';').str[0]).all(), 'rank 1 changed'
    shutil.copy2(_sp, ROOT / 'submission_pre_frigid.csv')
    _out.to_csv(ROOT / 'submission.frigid.tmp', index=False)
    os.replace(ROOT / 'submission.frigid.tmp', _sp)
    print('[frigid] merge', json.dumps(FRIGID_STATS))
except Exception as exc:
    print('[frigid] merge skipped, submission unchanged:', repr(exc)[:300], json.dumps(FRIGID_STATS))
try:
    print(''.join(open(ROOT / 'frigid_ft.log').readlines()[-15:]))   # runner's last lines for the log
except Exception:
    pass
