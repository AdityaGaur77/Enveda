# ===== ditygr: TNPF - transductive family prior (family mix measured on the hidden test itself) =====
# NPF takes its family mix (alkaloids, terpenoids, ...) from the 250 enveda-np-examples. TNPF measures it on THIS test:
#   q_k = family mix of the rank-1 answers (rank 1 is right ~half the time; isomer errors mostly share the family),
#   b_k = family mix of the rank 2-25 candidates (what the pools offer),
#   ratio_k = ((n_k + S b_k) / (n + S)) / b_k.
# ranks 2-25: key = -1.5 ln(rank) + TNPF_LAM * clip(ln ratio, -2, 2) (0 for unknown family), stable sort.
# Rank 1 never moves. No candidate is added or dropped. Gate: >= 30 known rank-1 families and a non-flat ratio
# (max |ln ratio| >= 0.2), else nothing changes. Any error leaves submission.csv unchanged.
TNPF_LAM, TNPF_SMOOTH = 0.35, 20.0
TNPF_STATS = dict(lists=0, reordered=0, top1_known=0, cand=0, cand_known=0)
try:
    import re as _tn_re
    import numpy as _tn_np
    from collections import Counter as _tn_C
    from rdkit import Chem as _tn_Chem, RDLogger as _tn_RDL
    _tn_RDL.DisableLog('rdApp.*')

    def _tn_fam(v):  # first family of an np_pathway value (same parsing as NPF)
        if v is None:
            return None
        if not isinstance(v, str):
            try:
                v = list(v); v = v[0] if v else None
            except TypeError:
                v = str(v)
        if v is None:
            return None
        v = str(v).strip()
        if not v or v.lower() in ('nan', 'none', 'unknown', '[]'):
            return None
        return _tn_re.split(r'[|;,]', v.strip("[]'\" "))[0].strip(" '\"") or None

    _tn_npt = sorted(Path('/kaggle/input').rglob('natural_products.parquet'), key=lambda p: len(str(p)))
    _tn_nat = pd.read_parquet(_tn_npt[0], columns=['ik14', 'np_pathway']).dropna()
    _tn_of = {k: f for k, f in zip(_tn_nat.ik14, _tn_nat.np_pathway.map(_tn_fam)) if f}
    del _tn_nat
    _tn_cache = {}

    def _tn_family(smi):
        if smi not in _tn_cache:
            m = _tn_Chem.MolFromSmiles(smi)
            _tn_cache[smi] = _tn_of.get(_tn_Chem.MolToInchiKey(m)[:14]) if m is not None else None
        return _tn_cache[smi]

    def _tn_ratio(lists):
        top = _tn_C(f for f in (_tn_family(l[0]) for l in lists if l) if f)
        rest = _tn_C(f for l in lists for f in (_tn_family(s) for s in l[1:]) if f)
        n, nb = sum(top.values()), sum(rest.values())
        TNPF_STATS['top1_known'] = n
        if n < 30 or nb == 0:
            return None
        b = {k: c / nb for k, c in rest.items()}
        r = {k: _tn_np.log(((top.get(k, 0) + TNPF_SMOOTH * b[k]) / (n + TNPF_SMOOTH)) / b[k]) for k in b}
        return r if max(abs(v) for v in r.values()) >= 0.2 else None

    def _tn_reorder(lst, r):
        if len(lst) < 3:
            return lst
        f = [_tn_family(s) for s in lst[1:]]
        bonus = _tn_np.array([_tn_np.clip(r.get(x, 0.0), -2, 2) if x else 0.0 for x in f])
        key = -1.5 * _tn_np.log(_tn_np.arange(2, len(lst) + 1)) + TNPF_LAM * bonus
        TNPF_STATS['cand'] += len(f); TNPF_STATS['cand_known'] += sum(x is not None for x in f)
        return [lst[0]] + [lst[1:][i] for i in _tn_np.argsort(-key, kind='stable')]

    _sp = ROOT / 'submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _lists = [[x for x in s.split(';') if x] for s in _sub.smiles]
    _r = _tn_ratio(_lists)
    if _r is None:
        print('[tnpf] gate closed, submission unchanged', json.dumps(TNPF_STATS), flush=True)
    else:
        print('[tnpf] ln ratio', json.dumps({k: round(float(v), 3) for k, v in sorted(_r.items(), key=lambda t: -t[1])}), flush=True)
        _new = []
        for _l in _lists:
            TNPF_STATS['lists'] += 1
            _nl = _tn_reorder(_l, _r); TNPF_STATS['reordered'] += int(_nl != _l)
            _new.append(';'.join(_nl))
        _out = _sub.assign(smiles=_new)
        assert all(sorted(a.split(';')) == sorted(b) for a, b in zip(_new, _lists)), 'candidate set changed'
        assert all(a.split(';')[0] == (b or [''])[0] for a, b in zip(_new, _lists)), 'rank 1 moved'
        shutil.copy2(_sp, ROOT / 'submission_pre_tnpf.csv')
        _out.to_csv(ROOT / 'submission.tnpf.tmp', index=False); os.replace(ROOT / 'submission.tnpf.tmp', _sp)
        print('[tnpf] applied', json.dumps(TNPF_STATS), flush=True)
except Exception as exc:
    print('[tnpf] skipped, submission unchanged:', repr(exc)[:300], json.dumps(TNPF_STATS), flush=True)
