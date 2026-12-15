# ===== ditygr: fine-tuned MIST re-rank of the final lists (offline: timsTOF +0.044 MRR, other instruments +0.000) =====
# For each molecule: the fine-tuned ScaledMIST (trained on CASMI26 train spectra, timsTOF/NP weighted; dataset
# ditygr/casmi26-frigid-assets) predicts a Morgan r2 4096-bit fingerprint from the molecule's positive spectra, once per
# distinct candidate formula. Each candidate gets the Bernoulli log-likelihood of its own bits. New order =
# z(-log rank) + MR_W * z(ll). Lists with a library match >= MR_LIB_GATE keep their order. Every list keeps exactly its
# candidates. Any error -> submission.csv unchanged. Offline judge: analysis/frigid/mist_rerank.py (fair version).
MR_W = 0.75
MR_LIB_GATE = 0.9
MR_MAX_SPEC = 8
MR_STATS = dict(lists=0, scored=0, lib_kept=0, no_spectra=0, reordered=0, rank1_changed=0)
try:
    import sys as _mr_sys, numpy as _mr_np
    import torch as _mr_t
    from rdkit import Chem as _mr_Chem
    from rdkit.Chem import rdMolDescriptors as _mr_D, rdFingerprintGenerator as _mr_G
    _mr_src = next(p.parent for p in Path('/kaggle/input').rglob('mist_ft_best.pt'))
    _mr_sys.path[:0] = [str(_mr_src / 'src'), str(_mr_src)]
    import feat as _mr_F
    from mist.models.scaled import ScaledMIST as _mr_SM
    _ck = _mr_t.load(_mr_src / 'mist_ft_best.pt', map_location='cpu', weights_only=True)
    _mr_dev = 'cuda' if _mr_t.cuda.is_available() else 'cpu'
    _mr_m = _mr_SM(**_ck['config']); _mr_m.load_state_dict(_ck['state_dict'], strict=True); _mr_m = _mr_m.to(_mr_dev).eval()
    _mr_gen = _mr_G.GetMorganGenerator(radius=2, fpSize=4096)
    _te = pd.read_parquet(next(p for p in Path('/kaggle/input').rglob('test.parquet')),
                          columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'ionization_mode'])
    _te = _te[(_te.ionization_mode.str.lower() == 'positive') & _te.adduct.isin(set(_mr_F.ADDUCT))]
    _specs = {str(m): list(g.head(MR_MAX_SPEC).rename(columns={'ms2_mzs': 'mz', 'ms2_normalized_intensities': 'it'}).itertuples())
              for m, g in _te.groupby('molecule_id')}
    _lib = globals().get('LIB_MAX') or {}

    @_mr_t.no_grad()
    def _mr_pred(formula, specs):
        fs = [_mr_F.featurize(formula, s.adduct, _mr_np.asarray(s.mz, float), _mr_np.asarray(s.it, float), maxp=20) for s in specs]
        fs = [f for f in fs if f is not None]
        if not fs:
            return None
        b = _mr_F.collate(fs)
        b = {k: (v.to(_mr_dev) if hasattr(v, 'to') else v) for k, v in b.items()} if isinstance(b, dict) else b
        return _mr_m(b)[0].float().cpu().numpy().mean(0)

    _z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    _sp = ROOT / 'submission.csv'
    _sub = pd.read_csv(_sp, dtype=str, keep_default_na=False)
    _new = []
    for _m, _s in zip(_sub.molecule_id.astype(str), _sub.smiles):
        _lst = [x for x in _s.split(';') if x]; MR_STATS['lists'] += 1
        if len(_lst) < 2 or float(_lib.get(_m, 0.0)) >= MR_LIB_GATE:
            MR_STATS['lib_kept'] += int(len(_lst) >= 2); _new.append(_s); continue
        if _m not in _specs:
            MR_STATS['no_spectra'] += 1; _new.append(_s); continue
        _pf, _ll = {}, []
        for _c in _lst:
            _mol = _mr_Chem.MolFromSmiles(_c)
            _fo = _mr_D.CalcMolFormula(_mol) if _mol is not None else None
            if _fo is not None and _fo not in _pf:
                try:
                    _pf[_fo] = _mr_pred(_fo, _specs[_m])
                except Exception:
                    _pf[_fo] = None
            _p = _pf.get(_fo)
            if _p is None:
                _ll.append(_mr_np.nan); continue
            _b = _mr_gen.GetFingerprintAsNumPy(_mol).astype(bool)
            _ll.append(float(_mr_np.log(_mr_np.clip(_p[_b], 1e-6, 1)).sum() + _mr_np.log(_mr_np.clip(1 - _p[~_b], 1e-6, 1)).sum()))
        _ll = _mr_np.array(_ll)
        if _mr_np.isnan(_ll).all():
            _new.append(_s); continue
        _ll = _mr_np.where(_mr_np.isnan(_ll), _mr_np.nanmin(_ll), _ll)   # unscored candidates count as the worst scored one
        _o = _mr_np.argsort(-(_z(-_mr_np.log(_mr_np.arange(1, len(_lst) + 1))) + MR_W * _z(_ll)), kind='stable')
        _nl = [_lst[i] for i in _o]; MR_STATS['scored'] += 1
        MR_STATS['reordered'] += int(_nl != _lst); MR_STATS['rank1_changed'] += int(_nl[0] != _lst[0])
        _new.append(';'.join(_nl))
    _out = _sub.assign(smiles=_new)
    assert _out.molecule_id.tolist() == _sub.molecule_id.tolist()
    assert all(sorted(a.split(';')) == sorted([x for x in b.split(';') if x]) for a, b in zip(_out.smiles, _sub.smiles)), 'candidate set changed'
    shutil.copy2(_sp, ROOT / 'submission_pre_mist.csv')
    _out.to_csv(ROOT / 'submission.mist.tmp', index=False); os.replace(ROOT / 'submission.mist.tmp', _sp)
    print('[mist-rerank] applied', json.dumps(MR_STATS), 'device', _mr_dev, flush=True)
except Exception as exc:
    print('[mist-rerank] skipped, submission unchanged:', repr(exc)[:300], json.dumps(MR_STATS), flush=True)
