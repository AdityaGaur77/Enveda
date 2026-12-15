# ===== ditygr: LIBN - library-count prior (how many public train libraries record each candidate structure) =====
# All 250 enveda-np-examples have spectra in >= 2 public train libraries other than enveda-180. LIBN tests whether the
# hidden answers share this. ranks 2-25: key = -1.5 ln(rank) + LIBN_LAM * log1p(n_libs), stable sort (the APRIOR form);
# n_libs = distinct ingest_lib of train.parquet per inchikey14, excluding enveda-180 and enveda-np-examples.
# Rank 1 never moves. No candidate is added or dropped. Any error leaves submission.csv unchanged.
LIBN_LAM = 0.35
LIBN_STATS = dict(lists=0, reordered=0, cand=0, cand_known=0)
try:
    import numpy as _ln_np
    from rdkit import Chem as _ln_Chem, RDLogger as _ln_RDL
    _ln_RDL.DisableLog('rdApp.*')
    _ln_tp = sorted(Path('/kaggle/input').rglob('train.parquet'), key=lambda p: ('enveda-casmi26' not in str(p).lower(), len(str(p))))
    _ln_tr = pd.read_parquet(_ln_tp[0], columns=['ingest_lib', 'inchikey14'])   # competition file first
    _ln_tr = _ln_tr[~_ln_tr.ingest_lib.isin(['enveda-180', 'enveda-np-examples'])]
    _ln_n = _ln_tr.groupby('inchikey14').ingest_lib.nunique().to_dict()
    del _ln_tr
    _ln_cache = {}

    def _ln_count(smi):
        if smi not in _ln_cache:
            m = _ln_Chem.MolFromSmiles(smi)
            _ln_cache[smi] = _ln_n.get(_ln_Chem.MolToInchiKey(m)[:14], 0) if m is not None else 0
        return _ln_cache[smi]

    def _ln_reorder(lst):
        if len(lst) < 3:
            return lst
        c = _ln_np.array([_ln_count(s) for s in lst[1:]], float)
        key = -1.5 * _ln_np.log(_ln_np.arange(2, len(lst) + 1)) + LIBN_LAM * _ln_np.log1p(c)
        LIBN_STATS['cand'] += len(c); LIBN_STATS['cand_known'] += int((c > 0).sum())
        return [lst[0]] + [lst[1:][i] for i in _ln_np.argsort(-key, kind='stable')]

    assert _ln_reorder(['A', 'B', 'C']) [0] == 'A'
    _sp = ROOT / 'submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _new = []
    for _s in _sub.smiles:
        _lst = [x for x in _s.split(';') if x]; LIBN_STATS['lists'] += 1
        _nl = _ln_reorder(_lst); LIBN_STATS['reordered'] += int(_nl != _lst)
        _new.append(';'.join(_nl))
    _out = _sub.assign(smiles=_new)
    assert all(sorted(a.split(';')) == sorted([x for x in b.split(';') if x]) for a, b in zip(_out.smiles, _sub.smiles)), 'candidate set changed'
    assert all(a.split(';')[0] == ([x for x in b.split(';') if x] or [''])[0] for a, b in zip(_out.smiles, _sub.smiles)), 'rank 1 moved'
    shutil.copy2(_sp, ROOT / 'submission_pre_libn.csv')
    _out.to_csv(ROOT / 'submission.libn.tmp', index=False); os.replace(ROOT / 'submission.libn.tmp', _sp)
    print('[libn] applied', json.dumps(LIBN_STATS), flush=True)
except Exception as exc:
    print('[libn] skipped, submission unchanged:', repr(exc)[:300], json.dumps(LIBN_STATS), flush=True)
