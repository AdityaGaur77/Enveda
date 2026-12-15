# v50 (public obstacledeveloper "V1.1 metric audit and safe tail" / flexonafft): final metric-safe pass. Keep the first
# occurrence of every OFFICIAL metric identity in order (later duplicates only waste ranks), then fill free slots up to
# 25 from the fused-list overflow (ranks 26-40), the base-list tail (26-TOPN), engine 2 and the PubChem list. No existing
# identity can move down (checked per molecule; a failed check keeps the old list). METRIC_TAIL = 0: no change.
if CFG['METRIC_TAIL']:
    def _safe_extend(original, extra, limit=25):
        out, seen = [], set()
        for smi in list(original) + list(extra):
            smi = str(smi).strip()
            ident = metric_identity(smi)
            if ident is not None and ident not in seen:
                seen.add(ident); out.append(smi)
                if len(out) == limit:
                    break
        return out
    def _first_ranks(smis):
        r = {}
        for i, s in enumerate(smis, 1):
            ident = metric_identity(s)
            if ident is not None:
                r.setdefault(ident, i)
        return r
    _sub = pd.read_csv('submission.csv')
    _rows, _st = [], dict(changed=0, dup_removed=0, invalid_removed=0, filled=0, check_failed=0)
    for _mid, _s in zip(_sub.molecule_id, _sub.smiles):
        _orig = [x.strip() for x in str(_s).split(';') if x.strip() and x.strip() != 'CCO']
        _b = BASE_TAIL.get(_mid, BASE_TAIL.get(str(_mid), []))
        _e = ENG.get(str(_mid), {}) if isinstance(ENG, dict) else {}
        _p = (PC.get(_mid) or PC.get(str(_mid)) or {}) if isinstance(PC, dict) else {}
        _extra = list(FUSION_OVERFLOW.get(str(_mid), [])) + list(_b) + list(_e.get('smiles', []) or []) + list(_p.get('pc', []) or [])
        try:
            _clean = _safe_extend(_orig, [])
            _rev = _safe_extend(_clean, _extra)
            _old, _new = _first_ranks(_orig), _first_ranks(_rev)
            if not all(k in _new and _new[k] <= r for k, r in _old.items()):
                raise AssertionError('an identity moved down')
            _st['invalid_removed'] += sum(metric_identity(x) is None for x in _orig)
            _st['dup_removed'] += sum(metric_identity(x) is not None for x in _orig) - len(_old)
            _st['filled'] += len(_rev) - len(_clean)
        except Exception as _ex:
            if not IS_RERUN:
                raise
            print('metric tail failed -> list kept', _mid, repr(_ex)); _st['check_failed'] += 1
            _rev = _orig
        if not _rev:
            _rev = _orig or ['CCO']
        _st['changed'] += int(_rev != _orig)
        _rows.append((_mid, ';'.join(_rev[:25])))
    _fs = pd.DataFrame(_rows, columns=['molecule_id', 'smiles'])
    assert len(_fs) == len(_sub) and _fs.molecule_id.is_unique and _fs.smiles.notna().all()
    assert _fs.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    _fs.to_csv('submission.csv', index=False)
    print('v50 metric tail:', _st)
