BASE_ICE = True          # v19/v20: False = ICEBERG re-scoring of the base list switched off (PubChem-list ICEBERG kept)
# ICEBERG post-ranker isomer re-scoring (casmi26-iceberg). Optional: any failure keeps the ranker order.
import gc
ICE_SCORES, ice_stats = {}, dict(molecules=0, changed_top25=0, changed_top1=0)
BASE_TAIL = {}
try:
    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))
    _pyt = f'cp{sys.version_info.major}{sys.version_info.minor}'
    if _pyt != 'cp312':      # v72: browser image (Python 3.13); the ICE/GLACIER wheel set has a cp312 RDKit 2025.03
        try:
            import shutil as _sh
            _rw = sorted(glob.glob(f'/kaggle/input/**/rdkit-2025.03*{_pyt}*.whl.ice', recursive=True) +
                         glob.glob(f'/kaggle/input/**/rdkit-2025.3*{_pyt}*.whl.ice', recursive=True))
            assert _rw, f'no RDKit 2025.03 wheel for {_pyt} (attach ditygr/casmi26-rdkit2025-cp313)'
            _fix = '/kaggle/working/ice_pkg_' + _pyt
            if not os.path.isdir(_fix):
                os.makedirs(os.path.join(_fix, 'wheels'))
                for _n in os.listdir(ICE_PKG):
                    if _n != 'wheels':
                        os.symlink(os.path.join(ICE_PKG, _n), os.path.join(_fix, _n))
                for _w in glob.glob(os.path.join(ICE_PKG, 'wheels', '*')):
                    if not os.path.basename(_w).startswith('rdkit-'):
                        os.symlink(_w, os.path.join(_fix, 'wheels', os.path.basename(_w)))
                _sh.copyfile(_rw[0], os.path.join(_fix, 'wheels', os.path.basename(_rw[0])))
            ICE_PKG = _fix
            print('v72 ICE/GLACIER wheels for', _pyt, ':', sorted(os.listdir(os.path.join(_fix, 'wheels'))), flush=True)
        except Exception as _e:
            print('v72 PY313 WHEEL FIX FAILED', repr(_e), flush=True)
    sys.path.append(ICE_PKG)
    import fuse as ice_fuse
    del V, E, bank; gc.collect(); torch.cuda.empty_cache()
    # priority: molecules without a library-level match first (class 1 rarely changes), then the rest
    mids = sorted(BASE, key=lambda m: BASE[m][2])
    def _icand(smis_, forms_, top_n=40):     # v54 GL_ALLCAND: every listed candidate, else same-formula groups only
        if CFG['GL_ALLCAND']:
            return list(dict.fromkeys(smis_[:min(int(top_n), len(smis_))]))
        return ice_fuse.ice_candidates(smis_, forms_, top_n)
    cands = {m: (_icand(BASE[m][0], BASE[m][4], TOPN) if BASE_ICE else []) for m in mids}
    if ENG:                              # ADDED (ICE_UNION): also score our engine's candidates (same-formula groups
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF   # formed over the v4g top-N + engine top-40)
        from rdkit import Chem as _Ch
        def _f2(s):
            try:
                return _CMF(_Ch.MolFromSmiles(s))
            except Exception:
                return s
        n_add = 0
        for m in mids:
            e = ENG.get(str(m))
            if not e or not e.get('smiles'):
                continue
            bs, bk, bf = list(BASE[m][0][:TOPN]), set(BASE[m][1][:TOPN]), list(BASE[m][4][:TOPN])
            es = [s for s, k in zip(e['smiles'][:40], e['keys'][:40]) if k not in bk]
            ef = [_f2(s) for s in es]
            extra = _icand(bs + es, bf + ef, len(bs) + len(es))
            before = len(cands.get(m, []))
            cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))
            n_add += len(cands[m]) - before
        print('ICE_UNION: engine candidates added to ICE input:', n_add, flush=True)
    if ICE_PC:                          # also the PubChem-only list of molecules the v3.6 gate may use (lib_max < LIB_TAU)
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        from rdkit import Chem as _Chem
        def _form(s):
            try:
                return CalcMolFormula(_Chem.MolFromSmiles(s))
            except Exception:
                return s
        for m in mids:
            p = PC.get(m) if isinstance(PC, dict) else None
            if p and p.get('pc') and BASE[m][2] < LIB_TAU:
                p['pc_form'] = [_form(x) for x in p['pc']]
                extra = _icand(p['pc'], p['pc_form'], 25)
                cands[m] = list(dict.fromkeys(list(cands.get(m, [])) + extra))
    cands = {m: c for m, c in cands.items() if c}
    items = ice_fuse.build_ice_input(te, cands)
    print('ICE input molecules', len(items), 'candidates', sum(len(it['cands']) for it in items), f'{time.time()-T0:.0f}s', flush=True)
    # v45: ICEBERG coverage control. items are in lib_max order (lowest first). Only the selected molecules go to
    # ICEBERG; the others keep {smiles: None} entries, exactly like molecules the time budget did not reach (public v44:
    # 300 s -> ~70 molecules), so GLACIER still re-scores them in the final list.
    _lm = {str(m): BASE[m][2] for m in BASE}
    ice_items = [it for it in items if it['spectra'] and _lm.get(it['mid'], 0.0) < CFG['ICE_GATE_TAU']]
    if CFG['ICE_NOGL']:                  # v51: only molecules GLACIER cannot score (no [M+H]+ spectrum)
        ice_items = [it for it in items if it['spectra'] and not any(s.get('adduct') == '[M+H]+' for s in it['spectra'])]
    if CFG['ICE_MH_ONLY']:                 # v45: like GLACIER, ICEBERG sees [M+H]+ spectra only
        ice_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in ice_items]
        ice_items = [it for it in ice_items if it['spectra']]
    if CFG['ICE_MAX_MOLS'] > 0:
        ice_items = ice_items[:CFG['ICE_MAX_MOLS']]
    print('v45 ICE coverage: molecules sent', len(ice_items), 'of', len(items), '| max lib_max sent',
          round(max([_lm.get(it['mid'], 0.0) for it in ice_items] or [0.0]), 3), flush=True)
    ICE_SCORES = ice_fuse.run_ice(ICE_PKG, ice_items, workdir='/kaggle/working/ice_work', device='cuda', budget_s=ICE_BUDGET,
                                  site='/kaggle/working/ice_site')
    for it in items:
        ICE_SCORES.setdefault(it['mid'], {c: None for c in it['cands']})
    meta_f = '/kaggle/working/ice_work/ice_out.json.meta.json'
    if os.path.exists(meta_f):
        print('ICE meta', open(meta_f).read()[:1500])
except Exception as e:
    print('ICE FAILED -> ranker order kept:', repr(e))
# v4h: GLACIER third re-scoring term (casmi26-glacier) on the SAME runner input; any GLACIER failure -> v4g (ICE only)
GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), CFG['GL_LAM'], CFG['GL_BUDGET']
try:
    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))
    sys.path.append(GL_PKG)
    import gl_fuse
    gc.collect(); torch.cuda.empty_cache()   # ICE ran in its own (finished) process; free the notebook's cached GPU memory
    if CFG['GL_ADDUCTS'] != 'mh':        # v56: every spectrum of the 10 test adducts (both modes), runner adduct names
        _items_all = {it['mid']: it for it in ice_fuse.build_ice_input(te, {it['mid']: it['cands'] for it in items},
                                                                       covered_only=False)}
    def _gl_spectra(it):                 # v29: GLACIER on [M+H]+ only (v27: +0.006); v52 GL_NOMH: [M+Na]+ if no [M+H]+
        mh = [s for s in it['spectra'] if s.get('adduct') == '[M+H]+']
        if CFG['GL_ADDUCTS'] == 'all' or (CFG['GL_ADDUCTS'] == 'nomh' and not mh):
            return [dict(s, adduct=GL_AD_MAP[s['adduct']]) for s in _items_all[it['mid']]['spectra']
                    if s.get('adduct') in GL_AD_MAP]
        if mh or not CFG['GL_NOMH']:
            return mh
        return [s for s in it['spectra'] if s.get('adduct') == '[M+Na]+']
    gl_items = [dict(it, spectra=_gl_spectra(it)) for it in items]
    gl_items = [it for it in gl_items if it['spectra']]
    if CFG['GL_INSTR'] != 'auto':        # v56: instrument token for every spectrum (runner default: timsTOF -> QTOF)
        gl_items = [dict(it, spectra=[dict(s, instr=CFG['GL_INSTR']) for s in it['spectra']]) for it in gl_items]
    print('v29 GLACIER [M+H]+ only: molecules', len(gl_items), 'of', len(items), '| v56', CFG['GL_ADDUCTS'],
          CFG['GL_INSTR'], CFG['GL_CE_MODE'], CFG['GL_CKPT'] or 'stock ckpt',
          '| spectra', sum(len(it['spectra']) for it in gl_items))
    GL_RUN_PKG, GL_EXTRA = GL_PKG, []
    if CFG['GL_CKPT']:                   # v56: fine-tuned checkpoint (same format as ckpt/glacier.pt)
        GL_EXTRA = ['--ckpt', find(CFG['GL_CKPT'])]
        print('v56 GLACIER checkpoint', GL_EXTRA[1])
    _instr_any = CFG['GL_INSTR'] not in ('auto', 'Orbitrap', 'QTOF')     # v57: e.g. 'Unknown' = timsTOF slot of ft v2
    if CFG['GL_CE_MODE'] != 'mean' or CFG['GL_ADDUCTS'] != 'mh' or _instr_any:
        GL_RUN_PKG = gl_wrap_pkg(GL_PKG, dict(ce_mode=CFG['GL_CE_MODE'], instr_any=_instr_any,
                                              adducts=sorted(set(GL_AD_MAP.values())) if CFG['GL_ADDUCTS'] != 'mh' else None))
    GL_SCORES = gl_fuse.run_gl(GL_RUN_PKG, gl_items, workdir='/kaggle/working/gl_work', device='cuda', budget_s=GL_BUDGET,
                               site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=GL_EXTRA)
    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'
    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')
    if CFG['GL_BLIND_CKPT']:             # v59: fine-tuned GLACIER for the molecules the main run cannot score (no [M+H]+)
        try:
            _all = {it['mid']: it for it in ice_fuse.build_ice_input(te, {it['mid']: it['cands'] for it in items},
                                                                     covered_only=False)}
            _blind = []
            for it in items:
                if any(s.get('adduct') == '[M+H]+' for s in it['spectra']):
                    continue
                sp = [dict(s, adduct=GL_AD_MAP[s['adduct']], instr=CFG['GL_BLIND_INSTR'])
                      for s in _all[it['mid']]['spectra'] if s.get('adduct') in GL_AD_MAP]
                if sp:
                    _blind.append(dict(it, spectra=sp))
            _pkg = gl_wrap_pkg(GL_PKG, dict(ce_mode='mean', instr_any=True, adducts=sorted(set(GL_AD_MAP.values()))),
                               wdir='/kaggle/working/gl_wrap_blind')
            _GB2 = gl_fuse.run_gl(_pkg, _blind, workdir='/kaggle/working/gl_work_blind', device='cuda', budget_s=GL_BUDGET,
                                  site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'),
                                  extra_args=['--ckpt', find(CFG['GL_BLIND_CKPT'])])
            _nb = 0
            for _m, _d in _GB2.items():
                if _d and any(v is not None for v in _d.values()) and not any(
                        v is not None for v in (GL_SCORES.get(_m) or {}).values()):
                    GL_SCORES[_m] = _d; _nb += 1
            print('v59 GL_BLIND: molecules without [M+H]+', len(_blind), '| now scored by the fine-tuned GLACIER', _nb)
        except Exception as _e:
            print('v59 GL_BLIND failed -> main GLACIER only:', repr(_e))
    if CFG['GL_ENS'] and GL_SCORES:      # v58: 2nd GLACIER opinion = stock checkpoint on [M+H]+ (stock runner), averaged
      try:                               # own guard: a failure here keeps the primary GLACIER scores
          _items_b = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]
          _items_b = [it for it in _items_b if it['spectra']]
          _GB = gl_fuse.run_gl(GL_PKG, _items_b, workdir='/kaggle/working/gl_work_b', device='cuda', budget_s=GL_BUDGET,
                               site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'))
          def _zn(d):
              ks = [k for k, v in d.items() if v is not None]
              v = np.array([d[k] for k in ks], float)
              if len(v) >= 2 and v.std(ddof=1) > 0:
                  return dict(zip(ks, (v - v.mean()) / v.std(ddof=1)))
              return {k: 0.0 for k in ks}
          _members = [(GL_SCORES, 1.0), (_GB, CFG['GL_ENS_W'])]
          for _k, _spec in enumerate([x for x in CFG['GL_ENS_EXTRA'].split(';') if x.strip()]):   # v60: extra members
              _pat, _tok = (_spec.split('|') + ['QTOF'])[:2]
              _it = [dict(it, spectra=[dict(s, instr=_tok.strip()) for s in it['spectra'] if s.get('adduct') == '[M+H]+'])
                     for it in items]
              _it = [it for it in _it if it['spectra']]
              _pk = gl_wrap_pkg(GL_PKG, dict(ce_mode='mean', instr_any=True, adducts=None), wdir=f'/kaggle/working/gl_wrap_x{_k}')
              _GX = gl_fuse.run_gl(_pk, _it, workdir=f'/kaggle/working/gl_work_x{_k}', device='cuda', budget_s=GL_BUDGET,
                                   site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'),
                                   extra_args=['--ckpt', find(_pat.strip())])
              print('v60 GL_ENS_EXTRA member', _k, _pat, _tok, '| molecules scored',
                    sum(1 for v in _GX.values() if any(x is not None for x in v.values())))
              _members.append((_GX, 1.0))
          _n = 0
          for _m in set().union(*[set(d) for d, _ in _members]):
              ds = [(d.get(_m) or {}, ww) for d, ww in _members]
              if CFG['GL_ENS'] == 'z':
                  ds = [(_zn(d), ww) for d, ww in ds]
              out = {}
              for c in set().union(*[set(d) for d, _ in ds]):
                  vals = [(ww, d.get(c)) for d, ww in ds if d.get(c) is not None]
                  out[c] = sum(ww * v for ww, v in vals) / sum(ww for ww, _ in vals) if vals else None
              GL_SCORES[_m] = out; _n += 1
          _w = CFG['GL_ENS_W']
          print('v58 GL_ENS', CFG['GL_ENS'], 'weight of stock GLACIER', _w, '| molecules merged', _n,
                '| stock-run molecules', sum(1 for v in _GB.values() if any(x is not None for x in v.values())))
      except Exception as _e:
        print('v58 GL_ENS failed -> primary GLACIER only:', repr(_e))
except Exception as e:
    GL_SCORES = {}
    print('GL FAILED -> v4g behaviour (ICE only):', repr(e))
def gl_of(m):
    g = GL_SCORES.get(str(m), {}) if isinstance(GL_SCORES, dict) else {}
    return g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}
def gl_rerank(order0, smis, keys, scs, forms, ice, gl, top_n, tag=''):
    # z(scs) + ICE_LAM z(ice) + GL_LAM z(gl) in the same slots; no GL scores / any failure -> order0 (= v4g order)
    if not gl:
        return order0
    try:
        o = gl_fuse.rerank_multi(smis, keys, scs, forms, [ice, gl], [ICE_LAM, GL_LAM], top_n=top_n)
    except Exception as e:
        print('gl rerank failed', tag, repr(e)); return order0
    for k, v in (('molecules', 1), ('changed_vs_ice_top25', int(o[:25] != order0[:25])), ('changed_vs_ice_top1', int(o[:1] != order0[:1]))):
        gl_stats[tag + k] = gl_stats.get(tag + k, 0) + v
    return o
SCALES_BASE = None
if FUSE_MODE == 'global':                 # v45: one scale per column over all base lists (see c14b)
    _ent = []
    for m in BASE:
        _s, _k, _lm0, _sc, _f = BASE[m]
        _ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
        if BASE_ICE and ((_ice and any(v is not None for v in _ice.values()) and not CFG['ICE_NOGL']) or (CFG['GL_BASE'] and gl_of(m))):
            _ent.append((_s, _k, _sc, _f, [_ice, gl_of(m)], TOPN))
    SCALES_BASE = fit_scales(_ent)
    print('v45 global fusion scales (base lists; ranker, ICEBERG, GLACIER):', SCALES_BASE, '| lists', len(_ent))
    _ent = []
    for m in BASE:
        _p = PC.get(m) if (ICE_PC and isinstance(PC, dict)) else None
        _ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
        if _p and _p.get('pc_form') and _ice:
            _ent.append((_p['pc'], _p['pc_keys'], _p['pc_fz'], _p['pc_form'], [_ice, gl_of(m)], 25))
    SCALES_PC = fit_scales(_ent)
    print('v45 global fusion scales (PubChem lists; f.z, ICEBERG, GLACIER):', SCALES_PC, '| lists', len(_ent))
for m in list(BASE):
    smis, keys, lib_max, scs, forms = BASE[m]
    ice = ICE_SCORES.get(str(m), {}) if ICE_SCORES else {}
    gl = gl_of(m)
    # v46: GL_BASE=1 -> GLACIER also re-orders the base list when ICEBERG gave no scores (ice_fuse.rerank is then a no-op)
    # v51: ICE_NOGL keeps the base lists as they are (public casmi-v14 / V18: BASE_ICE False); ICEBERG acts on the
    # PubChem list below and on the final fused list (c19) only
    if BASE_ICE and ((ice and any(v is not None for v in ice.values()) and not CFG['ICE_NOGL']) or (CFG['GL_BASE'] and gl)):
        try:
            if FUSE_MODE == 'global':
                order = rerank_global(smis, keys, scs, forms, [ice, gl], [ICE_LAM, GL_LAM], TOPN, SCALES_BASE)
            else:
                order = ice_fuse.rerank(smis, keys, scs, forms, ice, lam=ICE_LAM, top_n=TOPN)
                order = gl_rerank(order, smis, keys, scs, forms, ice, gl, TOPN)
            s2 = [smis[i] for i in order]; k2 = [keys[i] for i in order]
            ice_stats['molecules'] += 1
            ice_stats['changed_top25'] += int(s2[:25] != smis[:25]); ice_stats['changed_top1'] += int(bool(s2) and s2[0] != smis[0])
            smis, keys = s2, k2
        except Exception as e:
            print('rerank failed', m, repr(e))
    BASE_TAIL[m] = list(smis[25:])      # v50: ranks 26-TOPN of the base list (METRIC_TAIL fills free slots from them)
    BASE[m] = (smis[:25], keys[:25], lib_max)
    p = PC.get(m) if (ICE_PC and isinstance(PC, dict)) else None
    if p and p.get('pc_form') and ice:
        try:                             # re-order the PubChem list by z(f.z) + lam z(ice) inside same-formula groups;
            if FUSE_MODE == 'global':
                o = rerank_global(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], [ice, gl], [ICE_LAM, GL_LAM], 25, SCALES_PC)
            else:
                o = ice_fuse.rerank(p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, lam=ICE_LAM, top_n=25)
                o = gl_rerank(o, p['pc'], p['pc_keys'], p['pc_fz'], p['pc_form'], ice, gl, 25, 'pc_')
            fz0 = p['pc_fz'][0]          # the gate keeps using the ORIGINAL top f.z (rel), so gate decisions are unchanged
            p['pc'] = [p['pc'][i] for i in o]; p['pc_keys'] = [p['pc_keys'][i] for i in o]
            if p.get('pc_pop') and len(p['pc_pop']) == len(o):
                p['pc_pop'] = [p['pc_pop'][i] for i in o]      # v31: keep popularity aligned with the re-ordered list
            p['pc_fz'] = [fz0] + [p['pc_fz'][i] for i in o][1:]
            ice_stats['pc_changed'] = ice_stats.get('pc_changed', 0) + int(o[:1] != [0])
        except Exception as e:
            print('pc rerank failed', m, repr(e))
print('ICE rerank stats', ice_stats, f'{time.time()-T0:.0f}s')
print('GL rerank stats', gl_stats, f'{time.time()-T0:.0f}s')