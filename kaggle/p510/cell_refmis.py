# ===== ditygr: REFMIS - reference-mismatch demotion =====
# A candidate that HAS reference spectra in train (same adduct) which do not match the query is probably wrong.
# Calibration (analysis/refmis/calib.py, 250 timsTOF enveda-np-examples vs refs from other public libraries):
#   best cosine < 0.2: truth 0.8 %, wrong same-formula structures 29 %;  < 0.35: truth ~1 %, wrong ~47 %.
# Ranks 1-10: best < REFMIS_T1 -> move down REFMIS_D1 places; best < REFMIS_T2 -> move down 1 place.
# Candidates without same-adduct references are untouched. No candidate is added or dropped. Fails closed.
REFMIS_T1, REFMIS_D1, REFMIS_T2, REFMIS_TOP, REFMIS_MAXR, REFMIS_CAP_S = 0.20, 3, 0.35, 10, 20, 1500.0
REFMIS_STATS = dict(lists=0, reordered=0, rank1_moved=0, cand_ref=0, hard=0, soft=0, timeout=False)
try:
    import time as _rm_time
    import numpy as _rm_np
    import pyarrow.parquet as _rm_pq
    from rdkit import Chem as _rm_Chem, RDLogger as _rm_RDL
    _rm_RDL.DisableLog('rdApp.*')
    _rm_t0 = _rm_time.monotonic()

    def _rm_cos(m1, i1, m2, i2, tol=0.02, min_match=3):  # same greedy matched-peak sqrt cosine as the calibration
        a = _rm_np.sqrt(_rm_np.asarray(i1, float)); b = _rm_np.sqrt(_rm_np.asarray(i2, float))
        m1 = _rm_np.asarray(m1, float); m2 = _rm_np.asarray(m2, float)
        if len(m1) == 0 or len(m2) == 0:
            return 0.0
        ii, jj = _rm_np.nonzero(_rm_np.abs(m1[:, None] - m2[None, :]) <= tol)
        if len(ii) == 0:
            return 0.0
        u1, u2, s, n = set(), set(), 0.0, 0
        for k in _rm_np.argsort(-(a[ii] * b[jj])):
            x, y = ii[k], jj[k]
            if x in u1 or y in u2:
                continue
            u1.add(x); u2.add(y); s += a[x] * b[y]; n += 1
        return s / (_rm_np.linalg.norm(a) * _rm_np.linalg.norm(b)) if n >= min_match else 0.0

    _rm_ik = {}

    def _rm_key(smi):
        if smi not in _rm_ik:
            m = _rm_Chem.MolFromSmiles(smi)
            _rm_ik[smi] = _rm_Chem.MolToInchiKey(m)[:14] if m is not None else None
        return _rm_ik[smi]

    _sp = ROOT / 'submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _lists = [[x for x in s.split(';') if x] for s in _sub.smiles]
    _need = {k for l in _lists for k in map(_rm_key, l[:REFMIS_TOP]) if k}
    _rm_tr = _rm_pq.read_table(COMP / 'train.parquet', columns=['ingest_lib', 'inchikey14', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'],
                               filters=[('inchikey14', 'in', sorted(_need))]).to_pandas()
    _rm_tr = _rm_tr[_rm_tr.ingest_lib != 'enveda-180']         # E180X owns enveda-180; calibration excluded it too
    _rm_ref = {k: g.head(REFMIS_MAXR) for k, g in _rm_tr.groupby(['inchikey14', 'adduct'])}
    del _rm_tr
    _rm_q = pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities'])
    _rm_q = {str(m): g for m, g in _rm_q.groupby('molecule_id')}

    def _rm_best(mid, key):
        qg = _rm_q.get(mid); best, nref = 0.0, 0
        if qg is None or key is None:
            return None
        for ad, qm, qi in zip(qg.adduct, qg.ms2_mzs, qg.ms2_normalized_intensities):
            g = _rm_ref.get((key, ad))
            if g is None:
                continue
            nref += len(g)
            for m2, i2 in zip(g.ms2_mzs, g.ms2_normalized_intensities):
                best = max(best, _rm_cos(qm, qi, m2, i2))
        return best if nref else None

    def _rm_reorder(mid, lst):
        if len(lst) < 2:
            return lst
        pos = _rm_np.arange(len(lst), dtype=float)
        for r, smi in enumerate(lst[:REFMIS_TOP]):
            if _rm_time.monotonic() - _rm_t0 > REFMIS_CAP_S:
                REFMIS_STATS['timeout'] = True
                break
            b = _rm_best(mid, _rm_key(smi))
            if b is None:
                continue
            REFMIS_STATS['cand_ref'] += 1
            if b < REFMIS_T1:
                pos[r] += REFMIS_D1 + 0.5; REFMIS_STATS['hard'] += 1
            elif b < REFMIS_T2:
                pos[r] += 1.5; REFMIS_STATS['soft'] += 1
        return [lst[i] for i in _rm_np.argsort(pos, kind='stable')]

    assert [x for x in _rm_np.argsort(_rm_np.array([3.5, 1, 2, 3, 4]), kind='stable')] == [1, 2, 3, 0, 4]
    _new = []
    for _m, _l in zip(_sub.molecule_id.astype(str), _lists):
        REFMIS_STATS['lists'] += 1
        _nl = _rm_reorder(_m, _l)
        REFMIS_STATS['reordered'] += int(_nl != _l); REFMIS_STATS['rank1_moved'] += int(bool(_l) and _nl[0] != _l[0])
        _new.append(';'.join(_nl))
    assert all(sorted(a.split(';')) == sorted(b) for a, b in zip(_new, _lists) if b), 'candidate set changed'
    shutil.copy2(_sp, ROOT / 'submission_pre_refmis.csv')
    _sub.assign(smiles=_new).to_csv(ROOT / 'submission.refmis.tmp', index=False); os.replace(ROOT / 'submission.refmis.tmp', _sp)
    print('[refmis] applied', json.dumps(REFMIS_STATS), '%.0f s' % (_rm_time.monotonic() - _rm_t0), flush=True)
except Exception as exc:
    print('[refmis] skipped, submission unchanged:', repr(exc)[:300], json.dumps(REFMIS_STATS), flush=True)
