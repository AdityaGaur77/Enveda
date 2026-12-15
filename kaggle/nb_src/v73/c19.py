
ALPHA, KRR = CFG['ALPHA'], CFG['KRR']
FINAL_POP_LAM = CFG['FINAL_POP_LAM']
POPK = {}
if FINAL_POP_LAM > 0:
    _ls = np.load(find('pool_lsid.npy')).astype(np.float64); _lp = np.load(find('pool_lpmid.npy')).astype(np.float64)
    _pk = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['key']).key.values
    assert len(_pk) == len(_ls)
    _pp = _ls + _lp
    if any(VEND_W):
        _pp = _pp + vend_bonus(np.load(find('pool_vflags.npy')), np.load(find('pool_nvend.npy')))
    POPK = dict(zip(_pk, _pp))
    _npc = 0
    for _p in (PC.values() if isinstance(PC, dict) else []):
        for _k, _v in zip(_p.get('pc_keys', []), _p.get('pc_pop', [])):
            if _k not in POPK:
                POPK[_k] = float(_v); _npc += 1
    print('v31 final popularity term: lam', FINAL_POP_LAM, '| pool keys', len(_pk), '| PubChem keys', _npc)
from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF2
from rdkit import Chem as _Ch2
def _form2(s):
    try:
        return _CMF2(_Ch2.MolFromSmiles(s))
    except Exception:
        return s
# v50: the OFFICIAL metric identity (metric notebook casmi-mean-reciprocal-rank, current version): stereochemistry is
# removed BEFORE tautomer canonicalisation, then InChIKey14 (+ heavy-atom composition, as public V1.1 / flexonafft).
# chem.score_key keeps stereo during canonicalisation, so two guesses the metric treats as one can get different keys.
from functools import lru_cache as _lru
from rdkit.Chem.MolStandardize import rdMolStandardize as _rms
_TAUT50 = _rms.TautomerEnumerator()
def _ik14_metric(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = _Ch2.MolFromSmiles(smiles)
        if mol is None:
            return None
        _Ch2.RemoveStereochemistry(mol)
        return _Ch2.MolToInchiKey(_TAUT50.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None
def _heavy_comp(smiles):
    mol = _Ch2.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    c = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'H':
            c[a.GetSymbol()] = c.get(a.GetSymbol(), 0) + 1
    return tuple(sorted(c.items()))
@_lru(maxsize=200000)
def metric_identity(smiles):
    k = _ik14_metric(smiles)
    return (k, _heavy_comp(smiles)) if k else None
FUSION_OVERFLOW = {}                    # v50: fused-list ranks 26-40 per molecule (METRIC_TAIL)
ENG2B_W, _ENGB_CUR = float(CFG['ENG2B_W']), []   # v70: 3rd list (engine 2 with megayak FPNets), set per molecule
CL1_ON = float(CFG['CL1_W']) > 0          # v72: when on, the 3rd list is the CL1 list (weight CL1_W) and ENG2B is not used
_EB_W, _EB_VO = (float(CFG['CL1_W']), CFG['CL1_VOTES_ONLY']) if CL1_ON else (ENG2B_W, CFG['ENG2B_VOTES_ONLY'])
def fuse2(v_smis, e_smis, e_keys, n=None, alpha=None, tail=None):
    alpha = ALPHA if alpha is None else alpha
    n = int(CFG['FUSE_N']) if n is None else n   # v51: 40 = v50; public casmi-v13: 80
    if CFG['METRIC_FUSE']:              # v50 (public flexonafft): one vote per metric identity per engine, compact ranks
        sc, rep = {}, {}
        _eb = _ENGB_CUR
        if _EB_VO and _eb:   # v71: no new candidates (they would lack GLACIER scores)
            _known = {metric_identity(s) for s in list(v_smis) + list(e_smis)}
            _eb = [s for s in _eb if metric_identity(s) in _known]
        for cands, w in ((v_smis, 1.0), (e_smis, alpha)) + (((_eb, _EB_W),) if _EB_W > 0 and _eb else ()):
            seen = set()
            for s in cands:
                k = metric_identity(s)
                if k is None or k in seen:
                    continue
                seen.add(k)
                sc[k] = sc.get(k, 0.0) + w / (KRR + len(seen)); rep.setdefault(k, s)
        if tail:                         # v53 CONS_BACKFILL: tail = base-list ranks 26.. (engine-1 order)
            _v = {metric_identity(s) for s in v_smis}; _e = {metric_identity(s) for s in e_smis}; _add = set()
            for r_, s in enumerate(tail, 26):
                k = metric_identity(s)
                if k is None or k in _v or k not in _e or k in _add:
                    continue
                _add.add(k); sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r_)
        order = sorted(sc, key=lambda k: -sc[k])[:n]
        smis = [rep[k] for k in order]
        return smis, [chem.score_key(s) or s for s in smis], [sc[k] for k in order]
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + alpha / (KRR + r); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]
def _libmax(mid):                       # v48: lib_max of the molecule (c15 stores it as BASE[mid][2])
    b = BASE.get(mid, BASE.get(str(mid)))
    return float(b[2]) if b is not None else 0.0
def _gl_lam_of(lm):                     # v63: stronger GLACIER where the library has no good match
    return CFG['GL_LAM_HI'] if CFG['GL_LAM_HI'] >= 0 and lm < CFG['GL_HI_TAU'] else GL_LAM
def _alpha_of(lm):                      # v48 (public Apex v180): stronger engine-2 vote when the library match is weak
    return CFG['ALPHA_LOW'] if CFG['ALPHA_LOW'] > 0 and lm < CFG['ALPHA_LOW_TAU'] else ALPHA
def _diversify(smis, keys, forms, gl, start=7, cap=5, zgap=0.5):
    """v48 (public Apex v180): in ranks 8-25 keep at most `cap` structures of a formula whose GLACIER top-2 z-gap
    is under `zgap` (an unresolved isomer cluster); the extra members move behind the rest, order otherwise kept."""
    n = len(smis)
    if n <= start or not isinstance(gl, dict) or not gl:
        return smis, keys
    byf = {}
    for i, f in enumerate(forms):
        byf.setdefault(f, []).append(i)
    uncertain = set()
    for f, idx in byf.items():
        vals = []
        for i in idx:
            v = gl.get(smis[i])
            if v is None:
                v = gl.get(keys[i])
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv == fv:
                vals.append(fv)
        if len(vals) < 2:
            uncertain.add(f)
            continue
        a = np.asarray(vals, np.float64)
        sd = float(a.std(ddof=1))
        if sd < 1e-12:
            uncertain.add(f)
            continue
        z = np.sort((a - a.mean()) / sd)
        if float(z[-1] - z[-2]) < zgap:
            uncertain.add(f)
    cnt, kept, rest = {}, [], []
    for i in range(n):
        f = forms[i] if i < len(forms) else ''
        if i >= start and f in uncertain and cnt.get(f, 0) >= cap:
            rest.append(i)
        else:
            kept.append(i)
            cnt[f] = cnt.get(f, 0) + 1
    order = kept + rest
    return [smis[i] for i in order], [keys[i] for i in order]
def _take(o, *lists):                   # re-order several aligned lists by the same index order
    return [[l[i] for i in o] for l in lists]

if ENG:
    v4 = pd.read_csv('submission.csv')
    changed = n_ice = 0; out = []
    n48 = dict(lib_shield=0, cons_shield=0, alpha_low=0, diversified=0, backfilled=0, frag=0, frag_all=0, xform=0, gl_hi=0, mist=0)
    SCALES_FINAL = None
    if FUSE_MODE == 'global' and not FINAL_POP_LAM > 0:   # v45: one scale per column over all fused lists (c14b)
        _ent = []
        for mid, s in zip(v4.molecule_id, v4.smiles):
            _vs = [x for x in s.split(';') if x and x != 'CCO']
            _e = ENG.get(str(mid))
            _ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            if _e and _e['smiles'] and _ice:
                _fsm, _fk, _fsc = fuse2(_vs, _e['smiles'], _e['keys'], alpha=_alpha_of(_libmax(mid)))
                _ent.append((_fsm, _fk, _fsc, [_form2(x) for x in _fsm], [_ice, gl_of(mid)], len(_fsm)))
        SCALES_FINAL = fit_scales(_ent)
        print('v45 global fusion scales (final lists; RRF, ICEBERG, GLACIER):', SCALES_FINAL, '| lists', len(_ent))
    for mid, s in zip(v4.molecule_id, v4.smiles):
        vs = [x for x in s.split(';') if x and x != 'CCO']
        e = ENG.get(str(mid))
        _ENGB_CUR = (ENGB.get(str(mid)) or {}).get('smiles', []) if ENG2B_W > 0 and isinstance(ENGB, dict) else []
        if CL1_ON:
            _ENGB_CUR = CL1LIST.get(str(mid), [])   # v72
        if e and e['smiles']:
            lm = _libmax(mid)
            alpha = _alpha_of(lm)
            _gll = _gl_lam_of(lm); n48['gl_hi'] += int(_gll != GL_LAM)
            _mist_done = False
            n48['alpha_low'] += int(alpha != ALPHA)
            # v48 shields (public Apex v180): the merged engine-1 top stays first when it is a library hit or when
            # engine 2 has the same top-1 structure; fusion and GLACIER may still re-order everything below it
            shield, shield_kind = None, None
            if vs and CFG['SHIELD_LIB'] and lm >= LIB_TAU:
                shield, shield_kind = vs[0], 'lib_shield'
            elif vs and CFG['SHIELD_CONS'] and e.get('keys') and chem.score_key(vs[0]) == e['keys'][0]:
                shield, shield_kind = vs[0], 'cons_shield'
            _tail = (BASE_TAIL.get(mid, BASE_TAIL.get(str(mid), [])) if CFG['CONS_BACKFILL'] and lm < LIB_TAU else None)
            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'], alpha=alpha, tail=_tail)
            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            _pops = [POPK.get(k) for k in fk] if FINAL_POP_LAM > 0 else None
            if _pops is not None and not ice:
                try:
                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_pops], [FINAL_POP_LAM], top_n=len(fsm))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('final pop rerank failed', mid, repr(ex))
            if ice and SCALES_FINAL:
                try:
                    o = rerank_global(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, gl_of(mid)], [ICE_LAM, _gll],
                                      len(fsm), SCALES_FINAL)
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('fused global rerank failed', mid, repr(ex))
            elif ice:
                try:
                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], ice, lam=ICE_LAM, top_n=len(fsm))
                    _g = gl_of(mid)
                    _mi = mist_of(mid, fsm[:CFG['FUSE_N']]) if MIST_LAM > 0 else {}   # v64: MIST next to GLACIER
                    n48['mist'] += int(bool(_mi)); _mist_done = True
                    if _g or _mi:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g or {}, _mi], [ICE_LAM, _gll, MIST_LAM], top_n=len(fsm))
                    if _pops is not None:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g or {}, _pops, _mi], [ICE_LAM, _gll, FINAL_POP_LAM, MIST_LAM], top_n=len(fsm))
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('fused ICE rerank failed', mid, repr(ex))
            if MIST_LAM > 0 and not _mist_done and len(fsm) > 1:
                try:                     # v64: molecules the GLACIER/ICE branch did not handle: MIST alone
                    _mi = mist_of(mid, fsm[:CFG['FUSE_N']])
                    if _mi:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_mi], [MIST_LAM], top_n=len(fsm))
                        n48['mist'] += 1
                        fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('mist rerank failed', mid, repr(ex))
            if CFG['FRAG_GAP_LAM'] > 0 and len(fsm) > 1 and not gl_of(mid) and not (ice and any(v is not None for v in ice.values())):
                try:                     # v52: no simulator covers this molecule -> MetFrag-lite within same-formula groups
                    _fr = dict(zip(fsm, frag_rescore.score_molecule(SPEC_OF.get(str(mid), []), fsm, cache=FRAG_CACHE)))
                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_fr], [CFG['FRAG_GAP_LAM']], top_n=len(fsm))
                    n48['frag'] += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('frag gap rerank failed', mid, repr(ex))
            _gx = gl_of(mid)
            if CFG['FRAG_ALL_LAM'] > 0 and len(fsm) > 1 and _gx:
                try:                     # v54: MetFrag-lite next to GLACIER inside same-formula groups (joint z-sum)
                    _fr = dict(zip(fsm, frag_rescore.score_molecule(SPEC_OF.get(str(mid), []), fsm, cache=FRAG_CACHE)))
                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_gx, _fr], [GL_LAM, CFG['FRAG_ALL_LAM']], top_n=len(fsm))
                    n48['frag_all'] += int(o[:25] != list(range(min(25, len(o)))))
                    fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('frag all rerank failed', mid, repr(ex))
            if CFG['GL_XFORM_LAM'] > 0 and len(fsm) > 1 and _gx:
                try:                     # v54: cross-formula GLACIER over the whole list, on top of the current order
                    _gv = []
                    for s_, k_ in zip(fsm, fk):
                        v_ = _gx.get(s_)
                        if v_ is None and k_ is not None:
                            v_ = _gx.get(k_)
                        try:
                            v_ = float(v_)
                        except (TypeError, ValueError):
                            v_ = float('nan')
                        _gv.append(v_ if np.isfinite(v_) else float('nan'))
                    _gv = np.asarray(_gv, np.float64); _ok = np.isfinite(_gv)
                    if _ok.sum() >= 2 and np.std(_gv[_ok]) > 1e-12:
                        _pos = 1.0 / (KRR + np.arange(1, len(fsm) + 1, dtype=np.float64))
                        _zp = (_pos - _pos.mean()) / (_pos.std() + 1e-12)
                        _zg = np.where(_ok, (_gv - _gv[_ok].mean()) / (_gv[_ok].std() + 1e-12), 0.0)
                        o = list(np.argsort(-(_zp + CFG['GL_XFORM_LAM'] * _zg), kind='stable'))
                        n48['xform'] += int(o[:25] != list(range(min(25, len(o)))))
                        fsm, fk, fsc = _take(o, fsm, fk, fsc)
                except Exception as ex:
                    print('cross-formula GLACIER failed', mid, repr(ex))
            if CFG['DIVERSIFY'] and len(fsm) > 7 and gl_of(mid):
                try:
                    _f0 = list(fsm)
                    fsm, fk = _diversify(fsm, fk, [_form2(x) for x in fsm], gl_of(mid), start=7, cap=5, zgap=0.5)
                    n48['diversified'] += int(fsm != _f0)
                except Exception as ex:
                    print('diversify failed', mid, repr(ex))
            if shield is not None and fsm and fsm[0] != shield:
                fsm = [shield] + [x for x in fsm if x != shield]
                n48[shield_kind] += 1
            changed += int(bool(vs) and fsm[:1] != vs[:1])
            FUSION_OVERFLOW[str(mid)] = list(fsm[25:])
            vs = fsm[:25]
            if CFG['BACKFILL'] and len(vs) < 25:          # v48: fill short lists from engine 2 (key-deduplicated)
                seen = {chem.score_key(x) or x for x in vs}; _n0 = len(vs)
                for c_ in e['smiles']:
                    ck = chem.score_key(c_) or c_
                    if ck not in seen:
                        seen.add(ck); vs.append(c_)
                    if len(vs) >= 25:
                        break
                n48['backfilled'] += int(len(vs) > _n0)
        out.append((mid, ';'.join(vs[:25]) if vs else 'CCO'))
    fs = pd.DataFrame(out, columns=['molecule_id', 'smiles'])
    assert len(fs) == len(v4) and fs.molecule_id.is_unique and fs.smiles.notna().all()
    assert fs.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    fs.to_csv('submission.csv', index=False)
    print('fused (+ICE) submission written; top-1 changed in', changed, '| ICE reordered', n_ice, f'{time.time()-T0:.0f}s')
    if MIST_LAM > 0:
        print('v64 MIST stats', mist_stats, '| MIST_LAM', MIST_LAM, '| final lists re-scored', n48['mist'])
    print('v48 final-list stats', n48, '| SHIELD_LIB', CFG['SHIELD_LIB'], 'SHIELD_CONS', CFG['SHIELD_CONS'],
          'ALPHA_LOW', CFG['ALPHA_LOW'], 'DIVERSIFY', CFG['DIVERSIFY'], 'BACKFILL', CFG['BACKFILL'])
