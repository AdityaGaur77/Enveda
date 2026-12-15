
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
def fuse2(v_smis, e_smis, e_keys, n=40):
    sc, smi_of = {}, {}
    for r, s in enumerate(v_smis, 1):
        k = chem.score_key(s) or s
        sc[k] = sc.get(k, 0.0) + 1.0 / (KRR + r); smi_of.setdefault(k, s)
    for r, (s, k) in enumerate(zip(e_smis, e_keys), 1):
        if not k:
            continue
        sc[k] = sc.get(k, 0.0) + ALPHA / (KRR + r); smi_of.setdefault(k, s)
    order = sorted(sc, key=lambda k: -sc[k])[:n]
    return [smi_of[k] for k in order], order, [sc[k] for k in order]

if ENG:
    v4 = pd.read_csv('submission.csv')
    changed = n_ice = 0; out = []
    SCALES_FINAL = None
    if FUSE_MODE == 'global' and not FINAL_POP_LAM > 0:   # v45: one scale per column over all fused lists (c14b)
        _ent = []
        for mid, s in zip(v4.molecule_id, v4.smiles):
            _vs = [x for x in s.split(';') if x and x != 'CCO']
            _e = ENG.get(str(mid))
            _ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            if _e and _e['smiles'] and _ice:
                _fsm, _fk, _fsc = fuse2(_vs, _e['smiles'], _e['keys'])
                _ent.append((_fsm, _fk, _fsc, [_form2(x) for x in _fsm], [_ice, gl_of(mid)], len(_fsm)))
        SCALES_FINAL = fit_scales(_ent)
        print('v45 global fusion scales (final lists; RRF, ICEBERG, GLACIER):', SCALES_FINAL, '| lists', len(_ent))
    for mid, s in zip(v4.molecule_id, v4.smiles):
        vs = [x for x in s.split(';') if x and x != 'CCO']
        e = ENG.get(str(mid))
        if e and e['smiles']:
            fsm, fk, fsc = fuse2(vs, e['smiles'], e['keys'])
            ice = ICE_SCORES.get(str(mid), {}) if isinstance(ICE_SCORES, dict) else {}
            _pops = [POPK.get(k) for k in fk] if FINAL_POP_LAM > 0 else None
            if _pops is not None and not ice:
                try:
                    o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [_pops], [FINAL_POP_LAM], top_n=len(fsm))
                    fsm = [fsm[i] for i in o]
                except Exception as ex:
                    print('final pop rerank failed', mid, repr(ex))
            if ice and SCALES_FINAL:
                try:
                    o = rerank_global(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, gl_of(mid)], [ICE_LAM, GL_LAM],
                                      len(fsm), SCALES_FINAL)
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm = [fsm[i] for i in o]
                except Exception as ex:
                    print('fused global rerank failed', mid, repr(ex))
            elif ice:
                try:
                    o = ice_fuse.rerank(fsm, fk, fsc, [_form2(x) for x in fsm], ice, lam=ICE_LAM, top_n=len(fsm))
                    _g = gl_of(mid)
                    if _g:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g], [ICE_LAM, GL_LAM], top_n=len(fsm))
                    if _pops is not None:
                        o = gl_fuse.rerank_multi(fsm, fk, fsc, [_form2(x) for x in fsm], [ice, _g or {}, _pops], [ICE_LAM, GL_LAM, FINAL_POP_LAM], top_n=len(fsm))
                    n_ice += int(o[:25] != list(range(min(25, len(o)))))
                    fsm = [fsm[i] for i in o]
                except Exception as ex:
                    print('fused ICE rerank failed', mid, repr(ex))
            changed += int(bool(vs) and fsm[:1] != vs[:1])
            vs = fsm[:25]
        out.append((mid, ';'.join(vs[:25]) if vs else 'CCO'))
    fs = pd.DataFrame(out, columns=['molecule_id', 'smiles'])
    assert len(fs) == len(v4) and fs.molecule_id.is_unique and fs.smiles.notna().all()
    assert fs.smiles.map(lambda s: len(s.split(';'))).max() <= 25
    fs.to_csv('submission.csv', index=False)
    print('fused (+ICE) submission written; top-1 changed in', changed, '| ICE reordered', n_ice, f'{time.time()-T0:.0f}s')
