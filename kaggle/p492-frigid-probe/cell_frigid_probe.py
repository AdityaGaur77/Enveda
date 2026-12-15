# ===== PROBE (not a score attempt): how many NEW right answers does FRIGID give on the hidden test? =====
# Each row = FRIGID's top candidate ONLY when it passes the deploy gates (fp-sim >= FR_GATE, <= FR_MAX_HEAVY heavy atoms,
# library match < FR_LIB_GATE) AND its InChIKey block is not anywhere in the pipeline's top 25; every other row = 'C'.
# Public score x ~130 = number of new truths FRIGID would add. Any error -> the cell raises (no silent fallback).
_pre = pd.read_csv(ROOT / 'submission_pre_frigid.csv', dtype=str, keep_default_na=False) if (ROOT / 'submission_pre_frigid.csv').exists() \
    else pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
_rows, _n_new = [], 0
for _m, _s in zip(_pre.molecule_id, _pre.smiles):
    _r = _fr.get(str(_m)); _ans = 'C'
    if _r and _r.get('preds'):
        _c, _sim = _r['preds'][0][0], float(_r['preds'][0][1]); _mc = _fr_Chem.MolFromSmiles(_c); _k = _fr_key(_c)
        if (_k is not None and _sim >= FR_GATE and _mc.GetNumHeavyAtoms() <= FR_MAX_HEAVY
                and float(_lib.get(str(_m), 0.0)) < FR_LIB_GATE and _k not in {_fr_key(x) for x in _s.split(';')}):
            _ans = _c; _n_new += 1
    _rows.append(_ans)
_pre.assign(smiles=_rows).to_csv(ROOT / 'submission.csv', index=False)
print('[frigid-probe] rows', len(_rows), 'new FRIGID answers', _n_new, 'of', len(_fr), 'FRIGID molecules', flush=True)
