# v64: MIST re-scorer. The NPLIB1 MIST encoder of MS-GPT (github.com/VIKI623/MS-GPT, Apache-2.0; dataset
# ditygr/casmi26-mist-nplib1 = module mistlite + mist_nplib1.pt) predicts a 4096-bit Morgan r2 fingerprint posterior
# from a molecule's [M+H]+ spectra, whose peaks are annotated with sub-formulae of a candidate formula. In the final
# list (c19) each same-formula group is re-sorted by z(fused) + GL_LAM z(GLACIER) + MIST_LAM z(cos(FP, posterior)).
# Panel (102 molecules MIST never saw): MIST alone 0.687 vs FPNet 0.391; R-style fusion 0.534 -> 0.700 with MIST.
MIST_LAM, MIST_PC_LAM = float(CFG['MIST_LAM']), float(CFG['MIST_PC_LAM'])
MIST_OK, _MIST_SPEC, _MIST_PI = False, {}, {}
mist_stats = dict(molecules=0, formulas=0, formula_fail=0, candidates=0)
if MIST_LAM > 0 or MIST_PC_LAM > 0:
    try:
        _mk = find('mist_nplib1.pt')
        sys.path.insert(0, os.path.dirname(_mk))
        import torch as _torch
        from mistlite.mist_nplib1_encoder import NPLIB1MISTEncoder
        from mistlite.annotate import annotate as _mist_annotate, parse_formula as _mist_pf
        from rdkit import Chem as _mChem
        from rdkit.Chem import AllChem as _mAC, rdMolDescriptors as _mMD
        MIST_ENC = NPLIB1MISTEncoder(checkpoint_path=_mk, device='cuda' if _torch.cuda.is_available() else 'cpu')
        for _mid, _sub in te.groupby('molecule_id', sort=False):
            _l = []
            for r in _sub.itertuples():
                if r.adduct != '[M+H]+':
                    continue
                _ce = r.collision_energy_ev
                _ce = np.atleast_1d(np.asarray(_ce, dtype=float)) if _ce is not None else np.zeros(0)
                _ce = _ce[np.isfinite(_ce)]
                _l.append((np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64),
                           float(r.precursor_mz), float(_ce.mean()) if len(_ce) else float('nan')))
            if _l:
                _MIST_SPEC[str(_mid)] = _l[:16]
        MIST_OK = True
        print('v64 MIST ready:', _mk, '| device', MIST_ENC.device, '| molecules with [M+H]+', len(_MIST_SPEC), '| MIST_LAM', MIST_LAM, '| MIST_PC_LAM', MIST_PC_LAM)
    except Exception as _e:
        print('MIST FAILED (setup):', repr(_e)[:300])


def _mist_pi(mid, formula):
    """MIST posterior (4096,) for molecule mid read with candidate formula `formula`, or None."""
    key = (str(mid), formula)
    if key in _MIST_PI:
        return _MIST_PI[key]
    pi = None
    try:
        d = _mist_pf(formula)
        n_combo = 1
        for v in d.values():
            n_combo *= v + 1
        if n_combo <= 3_000_000:                       # keep the sub-formula enumeration bounded
            items = []
            for mz, it, prec, ce in _MIST_SPEC.get(str(mid), []):
                pf = _mist_annotate(mz, it, formula, prec)
                if pf is not None:
                    items.append((pf, prec, ce))
            if items:
                pi = MIST_ENC.predict_from_raw([x[0] for x in items], [x[1] for x in items], [formula] * len(items),
                                               ['[M+H]+'] * len(items), [x[2] for x in items])
                pi = pi.float().cpu().numpy().mean(0)
                mist_stats['formulas'] += 1
    except Exception:
        mist_stats['formula_fail'] += 1
        pi = None
    _MIST_PI[key] = pi
    return pi


def mist_of(mid, smiles):
    """{smiles: cosine(Morgan r2 4096 FP, MIST posterior for its formula)} for the candidates MIST can score."""
    if not MIST_OK or str(mid) not in _MIST_SPEC:
        return {}
    out = {}
    for s in smiles:
        try:
            mol = _mChem.MolFromSmiles(s)
            if mol is None:
                continue
            pi = _mist_pi(mid, _mMD.CalcMolFormula(mol))
            if pi is None:
                continue
            z = np.asarray(_mAC.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=4096), dtype=np.float32)
            out[s] = float(z @ pi / (np.linalg.norm(z) * np.linalg.norm(pi) + 1e-9))
        except Exception:
            continue
    if out:
        mist_stats['molecules'] += 1; mist_stats['candidates'] += len(out)
    return out


# v64 MIST_PC_LAM: re-order the PubChem-only list (molecules with a weak library match, the lists the merge gate can
# use) inside same-formula groups by z(current order) + MIST_PC_LAM z(MIST). The panel candidates are exactly such
# lists (top PubChem by FPNet A+B): MIST alone 0.687 vs FPNet 0.391 there. The gate keeps the original top f.z.
if MIST_OK and MIST_PC_LAM > 0 and isinstance(PC, dict):
    _pcst = dict(lists=0, scored=0, top_changed=0, failed=0)
    for _m, _p in PC.items():
        if not _p or not _p.get('pc_form') or len(_p.get('pc', [])) < 2:
            continue
        _pcst['lists'] += 1
        try:
            _mi = mist_of(_m, _p['pc'])
            if not _mi:
                continue
            _pcst['scored'] += 1
            _n = len(_p['pc'])
            _forms = []                                # fresh: c15's ICE re-order does not carry pc_form along
            for _s in _p['pc']:
                _mol = _mChem.MolFromSmiles(_s)
                _forms.append(_mMD.CalcMolFormula(_mol) if _mol is not None else _s)
            _p['pc_form'] = _forms
            _o = gl_fuse.rerank_multi(_p['pc'], _p['pc_keys'], list(np.linspace(1.0, 0.0, _n)), _p['pc_form'], [_mi],
                                      [MIST_PC_LAM], top_n=_n)
            _fz0 = _p['pc_fz'][0]
            for _k in ('pc', 'pc_keys', 'pc_form'):
                _p[_k] = [_p[_k][i] for i in _o]
            if _p.get('pc_pop') and len(_p['pc_pop']) == _n:
                _p['pc_pop'] = [_p['pc_pop'][i] for i in _o]
            _p['pc_fz'] = [_fz0] + [_p['pc_fz'][i] for i in _o][1:]
            _pcst['top_changed'] += int(_o[:1] != [0])
        except Exception as _e:
            _pcst['failed'] += 1
            print('mist pc rerank failed', _m, repr(_e)[:200])
    print('v64 MIST PubChem-list re-rank', _pcst, '| MIST_PC_LAM', MIST_PC_LAM)
