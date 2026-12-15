# ---- RRK body (analysis/rrk/rrk_cell_body.py, embedded verbatim by analysis/rrk/build_nb.py) ----
# Needs: ROOT, CODE, INPUT, NB_T0, SAMPLE_IDS, MODEL_PINS, PUB_BUNDLE, OURS_BUNDLE (notebook globals) and the blobs
# RRK_LIB_B64 / RRK_RF_B64 / RRK_MODEL_Z / RRK_FEATS (+ their sha256) defined above. Mock runs set RRK_PATHS_OVERRIDE.
import os as _os, sys as _sys, json as _json, time as _time, base64 as _b64, zlib as _zlib, hashlib as _hl
import shutil as _sh, subprocess as _sp, glob as _glob, types as _types, importlib.util as _ilu, traceback as _tb
import collections as _col
import numpy as _np
import pandas as _pd

RRK_TOPK = 20
RRK_HARD_LIMIT_H = 11.0          # Kaggle GPU session limit is 12 h; RRK never starts its GLACIER run past this
RRK_GL_BUDGET = 2400.0           # seconds for the GLACIER run (~24k predictions at ~86/s on a T4 = ~5 min expected)
RRK_SAN_BEST_SHA = '969d13443fcf168eae1e00e56a8e0ae87dcb16f337cb6dbac959e7cd218f089c'   # sanpier best_validation
RRK_CTRL_SHA = 'f7e2383fe5fc0cc85e7333d308bc7201144574f2eef6b59000570d171e0758a7'       # bench control (= bgunshui recipe)
RRK_CFG_SHA = '563fb2a2a81ca48ea094f9ab78c157a48a6e9a5503e85e6ce8f0fb3615c1cc03'
RRK_GLR_SHA = '5c4f74313ac54263d05d987c39d012d81ec57c5f35e1095ecd49a5bcb6440fca'        # gl_runner.py of the bench
RRK_GLCK_SHA = '9192e4c2eeafe83317d5a2c2641e1fc4d68934488757a4faafeb66f2ab397a12'       # stock glacier.pt of the bench


def _rrk_sha(path, n=1 << 22):
    h = _hl.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(n), b''):
            h.update(b)
    return h.hexdigest()


def _rrk_find(pattern):
    hits = sorted(_glob.glob(str(INPUT / '**' / pattern), recursive=True), key=len)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def _rrk_paths():
    import torch as _torch
    p = {}
    sans = [_os.path.dirname(h) for h in sorted(_glob.glob(str(INPUT / '**/best_validation_model.pt'), recursive=True), key=len)
            if 'casmi-spectrum-model-v1' in h]
    sans = [d for d in sans if all(_os.path.isfile(_os.path.join(d, f)) for f in ('features.py', 'model.py', 'config.json'))]
    assert sans, 'sanpier best_validation_model.pt not found'
    p['san_dir'] = sans[0]
    p['san_ckpt'] = _os.path.join(sans[0], 'best_validation_model.pt')
    ours = globals().get('OURS_BUNDLE'); pub = globals().get('PUB_BUNDLE')
    assert ours and str(ours) != str(pub) and _os.path.isfile(_os.path.join(str(ours), 'final_model.pt')), \
        'bgunshui scorer-v2 model not attached (OURS_BUNDLE == public bundle)'
    p['ctrl_ckpt'] = _os.path.join(str(ours), 'final_model.pt')
    p['ctrl_cfg_used'] = _os.path.join(str(ours), 'config_used.json')
    p['pool_meta'] = _rrk_find('pool_meta.parquet')
    p['pool_lsid'] = _rrk_find('pool_lsid.npy'); p['pool_lpmid'] = _rrk_find('pool_lpmid.npy')
    try:
        p['pc_ik14'] = _rrk_find('pc_ik14.npy'); p['pc_lsid'] = _rrk_find('pc_lsid.npy'); p['pc_lpmid'] = _rrk_find('pc_lpmid.npy')
    except FileNotFoundError:
        p['pc_ik14'] = None
    p['chem'] = _rrk_find('casmi26-v4b-models/**/casmi/chem.py')
    p['gl_pkg'] = _os.path.dirname(_rrk_find('casmi26-glacier/**/gl_runner.py'))
    try:
        p['wheels'] = _os.path.join(_os.path.dirname(_rrk_find('casmi26-iceberg/**/ice_runner.py')), 'wheels')
    except FileNotFoundError:
        p['wheels'] = None
    p['site'] = '/kaggle/working/ice_site'
    p['python'] = _sys.executable
    p['device'] = 'cuda' if _torch.cuda.is_available() else 'cpu'
    p['frag_dir'] = str(ROOT)
    p['check_shas'] = True
    return p


def _rrk_load_net(code_dir, ckpt, device):
    import torch as _torch
    pkg = '_rrk_san'
    if pkg not in _sys.modules:
        m = _types.ModuleType(pkg); m.__path__ = [str(code_dir)]; _sys.modules[pkg] = m
        for name in ('features', 'model'):
            spec = _ilu.spec_from_file_location(pkg + '.' + name, _os.path.join(code_dir, name + '.py'))
            mod = _ilu.module_from_spec(spec); _sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    feat, cls = _sys.modules[pkg + '.features'], _sys.modules[pkg + '.model'].SpectrumCandidateModel
    cfg = _json.load(open(_os.path.join(code_dir, 'config.json')))
    net = cls(cfg).to(device)
    net.load_state_dict(_torch.load(ckpt, map_location=device, weights_only=True)['state_dict'])
    net.eval()
    return net, feat, cfg


def _rrk_tier_pop(paths, keys, log):
    """std InChIKey14 -> max pc_lsid + max pc_lpmid over the tier rows of that key (= pool_lsid + pool_lpmid for
    94.5% of pool rows, corr 0.99, analysis/rrk/README). Keys not in the tier -> 0."""
    out = {k: 0.0 for k in keys}
    if not keys or not paths.get('pc_ik14'):
        return out, 0
    ik = _np.load(paths['pc_ik14'], mmap_mode='r'); ls = _np.load(paths['pc_lsid'], mmap_mode='r')
    lp = _np.load(paths['pc_lpmid'], mmap_mode='r')
    q = _np.unique(_np.array([k.encode() for k in keys], dtype='S14'))
    bs, bp, t0, CH = {}, {}, _time.time(), 5_000_000
    for a in range(0, len(ik), CH):
        c = _np.asarray(ik[a:a + CH]); w = _np.nonzero(_np.isin(c, q))[0]
        for j in w:
            k = c[j].decode()
            bs[k] = max(bs.get(k, 0.0), float(ls[a + j])); bp[k] = max(bp.get(k, 0.0), float(lp[a + j]))
    for k in bs:
        out[k] = bs[k] + bp[k]
    log(f'RRK tier lookup: {len(q)} keys, {len(bs)} found, {_time.time() - t0:.0f}s')
    return out, len(bs)


def _rrk_main():
    t_start = _time.time()
    log = lambda *a: print(*a, flush=True)
    rep = dict(status='init')
    sub_p = ROOT / 'submission.csv'
    orig = _pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    _sh.copyfile(sub_p, ROOT / 'submission_orig.csv')
    assert orig.molecule_id.tolist() == SAMPLE_IDS
    elapsed_h = (_time.time() - NB_T0) / 3600
    if elapsed_h > RRK_HARD_LIMIT_H - 0.5:
        rep.update(status='skipped_runtime', elapsed_h=round(elapsed_h, 2)); return rep
    paths = globals().get('RRK_PATHS_OVERRIDE') or _rrk_paths()
    # ---- sources, model, features
    lib_src, rf_src = _b64.b64decode(RRK_LIB_B64), _b64.b64decode(RRK_RF_B64)
    assert _hl.sha256(lib_src).hexdigest() == RRK_LIB_SHA and _hl.sha256(rf_src).hexdigest() == RRK_RF_SHA
    model_txt = _zlib.decompress(_b64.b64decode(RRK_MODEL_Z)).decode()
    assert _hl.sha256(model_txt.encode()).hexdigest() == RRK_MODEL_SHA
    (CODE / 'rrk_lib.py').write_bytes(lib_src); (CODE / 'rr_features.py').write_bytes(rf_src)
    for d in (str(CODE), paths['frag_dir']):
        if d not in _sys.path:
            _sys.path.insert(0, d)
    import frag_rescore as _frag
    for m in ('rrk_lib', 'rr_features'):
        _sys.modules.pop(m, None)
    import rr_features as _rf
    import rrk_lib as L
    feats = L.model_features(_rf)
    assert feats == list(RRK_FEATS), 'feature list differs from the trained model'
    if paths.get('check_shas'):
        assert _rrk_sha(paths['san_ckpt']) == RRK_SAN_BEST_SHA, 'sanpier best_validation checkpoint differs'
        for f in ('features.py', 'model.py', 'config.json'):
            assert _rrk_sha(_os.path.join(paths['san_dir'], f)) == MODEL_PINS[f], f
        assert _rrk_sha(_os.path.join(paths['gl_pkg'], 'gl_runner.py')) == RRK_GLR_SHA, 'gl_runner.py differs'
        assert _rrk_sha(_os.path.join(paths['gl_pkg'], 'ckpt', 'glacier.pt')) == RRK_GLCK_SHA, 'glacier.pt differs'
    rep['ctrl_sha256'] = _rrk_sha(paths['ctrl_ckpt'])
    rep['ctrl_equals_bench_control'] = rep['ctrl_sha256'] == RRK_CTRL_SHA
    cu = paths.get('ctrl_cfg_used')
    rep['ctrl_config_used_equals_bench'] = bool(cu and _os.path.isfile(cu) and _rrk_sha(cu) == RRK_CFG_SHA)
    log('RRK bgunshui model sha256', rep['ctrl_sha256'][:16], '| == bench control:', rep['ctrl_equals_bench_control'],
        '| config_used == bench:', rep['ctrl_config_used_equals_bench'])
    try:
        import lightgbm as _lgb
        booster = _lgb.Booster(model_str=model_txt); rep['scorer'] = f'lightgbm {_lgb.__version__}'
    except Exception as e:                                      # pure-numpy fallback
        booster = None; rep['scorer'] = f'numpy ({type(e).__name__})'
    npgbm = L.NumpyGBM(model_txt)
    import torch as _torch
    dev = paths['device']
    net_s, feat, cfg = _rrk_load_net(paths['san_dir'], paths['san_ckpt'], dev)
    net_c, _, _ = _rrk_load_net(paths['san_dir'], paths['ctrl_ckpt'], dev)
    spec = _ilu.spec_from_file_location('_rrk_chem', paths['chem']); chem = _ilu.module_from_spec(spec)
    spec.loader.exec_module(chem)
    from rdkit import Chem as _Chem, RDLogger as _RDL
    from rdkit.Chem import Descriptors as _Desc
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula as _CMF
    _RDL.DisableLog('rdApp.*')
    Pm = _pd.read_parquet(paths['pool_meta'], columns=['key', 'smiles', 'formula', 'mass'])
    ppop = _np.load(paths['pool_lsid']).astype(_np.float64) + _np.load(paths['pool_lpmid']).astype(_np.float64)
    assert len(ppop) == len(Pm)
    pidx = dict(zip(Pm.key.values, range(len(Pm))))
    # ---- per molecule features
    q = _pd.read_parquet(ROOT / 'effective_query_spectra.parquet')
    q['molecule_id'] = q.molecule_id.astype(str)
    qg = {m: g for m, g in q.groupby('molecule_id', sort=False)}
    status, frames, fp_rows, gl_items, need_tier = {}, [], [], [], {}
    cache, fcache, fpc_s = {}, {}, {}
    cov = _col.Counter()
    for mid, ans in zip(orig.molecule_id, orig.smiles):
        if mid not in qg:
            status[mid] = 'not_processed'; continue
        cands = [s for s in ans.split(';')][:RRK_TOPK]
        if len(cands) < 2:
            status[mid] = 'short_list'; continue
        try:
            g = qg[mid]
            spectra = L.clean_spectra([dict(mz=r.ms2_mzs, it=r.ms2_normalized_intensities, prec=r.precursor_mz,
                                            adduct=r.adduct, mode=r.ionization_mode, ce_ev=r.collision_energy_ev)
                                       for r in g.itertuples(index=False)])
            if not spectra:
                raise ValueError('no spectrum after the bench filters')
            nm = chem.neutral_mass(_np.array([s['prec'] for s in spectra], _np.float64), _np.array([s['adduct'] for s in spectra]))
            nm = nm[_np.isfinite(nm)]
            if not len(nm):
                raise ValueError('no neutral mass')
            target = float(_np.median(nm))
            neur = {'nn': L.neural_per_spectrum(net_s, feat, cfg, spectra, cands, _torch, dev, fpc_s),
                    'nn_ctrl': L.neural_per_spectrum(net_c, feat, cfg, spectra, cands, _torch, dev, fpc_s)}
            rr = L.rr8_per_spectrum(_rf, _frag, spectra, cands, cache, fcache)
            A = L.aggregate(_rf, spectra, cands, rr, neur)
            if A[list(_rf.CAND_FEATURES)].isna().any().any():
                raise ValueError('a candidate is unparsable for the fragment features')
            pop, mass, form, tkeys = [], [], [], []
            for s in cands:
                k = chem.score_key(s)
                if k is not None and k in pidx:
                    i = pidx[k]; pop.append(float(ppop[i])); mass.append(float(Pm.mass.values[i]))
                    form.append(str(Pm.formula.values[i])); tkeys.append(None); cov['pop_pool'] += 1
                else:
                    m = _Chem.MolFromSmiles(s)
                    if m is None:
                        raise ValueError('unparsable candidate')
                    pop.append(_np.nan); mass.append(float(_Desc.ExactMolWt(m))); form.append(_CMF(m))
                    tkeys.append(_Chem.MolToInchiKey(m)[:14]); cov['pop_tier_lookup'] += 1
            A['pop'] = pop
            A['mass_ppm'] = (_np.array(mass) - target) / target * 1e6
            A['formula'] = form; A['mid'] = mid; A['smiles'] = cands; A['gl'] = _np.nan
            need_tier[mid] = tkeys
            frames.append(A)
            fp_rows += [fpc_s[s] > 0 for s in cands]
            it = L.gl_item(mid, spectra, cands)
            if it is not None:
                gl_items.append(it)
            status[mid] = 'features_ok'
            cov['n_spectra'] += len(spectra)
            cov['n_spectra_nn_usable'] += len(neur['nn'][0])
        except Exception as e:
            status[mid] = f'feature_error: {type(e).__name__}: {str(e)[:120]}'
    log('RRK features:', _col.Counter(v.split(':')[0] for v in status.values()), f'{_time.time() - t_start:.0f}s')
    if not frames:
        rep.update(status='no_molecule_with_features', molecules=dict(_col.Counter(status.values()))); return rep
    tier, n_found = _rrk_tier_pop(paths, sorted({k for v in need_tier.values() for k in v if k}), log)
    cov['pop_tier_found'] = n_found
    for A in frames:
        tk = need_tier[A.mid.iloc[0]]
        A['pop'] = [p if t is None else tier.get(t, 0.0) for p, t in zip(A['pop'], tk)]
    # ---- GLACIER (bench definition) in its own process
    gl_res, gl_meta = {}, {}
    remaining = RRK_HARD_LIMIT_H * 3600 - (_time.time() - NB_T0)
    budget = float(min(RRK_GL_BUDGET, remaining - 900))
    if gl_items and budget > 120:
        drv = CODE / 'rrk_gl_driver.py'; drv.write_text(L.GL_DRIVER)
        inp, out = ROOT / 'rrk_gl_in.json', ROOT / 'rrk_gl_out.json'
        inp.write_text(_json.dumps(gl_items))
        args = [paths['python'], str(drv), paths['gl_pkg'], str(inp), str(out), '--device', dev, '--budget', str(budget),
                '--site', paths['site'], '--any-rdkit', '--quiet']
        if paths.get('wheels'):
            args += ['--wheels', paths['wheels']]
        t0 = _time.time()
        try:
            r = _sp.run(args, stdout=_sp.PIPE, stderr=_sp.STDOUT, text=True, timeout=budget + 900)
            log('RRK GLACIER rc', r.returncode, (r.stdout or '')[-600:].replace('\n', ' | '))
            gl_res = _json.loads(out.read_text()) if out.is_file() else {}
            mf = str(out) + '.meta.json'
            gl_meta = _json.loads(open(mf).read()) if _os.path.isfile(mf) else {}
        except Exception as e:
            log('RRK GLACIER FAILED', repr(e)[:300])
        log('RRK GLACIER', {k: gl_meta.get(k) for k in ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_scored',
                                                         'n_pred', 'pred_per_s', 'seconds')}, f'{_time.time() - t0:.0f}s')
    rep['gl_meta'] = {k: gl_meta.get(k) for k in ('status', 'n_mols', 'n_mols_scored', 'n_cands', 'n_scored', 'n_pred',
                                                  'pred_per_s', 'seconds', 'device', 'rdkit')}
    gl_mids = {it['mid'] for it in gl_items}
    for A in frames:
        mid = A.mid.iloc[0]
        if mid in gl_mids:
            sc = gl_res.get(mid) or {}
            A['gl'] = [_np.nan if sc.get(s) is None else float(sc[s]) for s in A.smiles]
            if A.gl.notna().sum() == 0:
                status[mid] = 'gl_missing'                     # had an [M+H]+ spectrum but no GLACIER score: keep order
    cov['molecules_gl_scored'] = int(sum(status.get(m) == 'features_ok' for m in gl_mids))
    cov['molecules_no_mh'] = int(sum(1 for A in frames if A.mid.iloc[0] not in gl_mids))
    # ---- model
    keep = [i for i, A in enumerate(frames) if status[A.mid.iloc[0]] == 'features_ok']
    if not keep:
        rep.update(status='no_molecule_scored', molecules=dict(_col.Counter(status.values()))); return rep
    off = _np.cumsum([0] + [len(A) for A in frames])
    D = _pd.concat([frames[i] for i in keep], ignore_index=True)
    fps = _np.stack([fp_rows[j] for i in keep for j in range(off[i], off[i + 1])])
    D, f2 = L.list_features(D, fps, _rf)
    assert f2 == feats
    X = D[feats].values.astype(_np.float32)
    pn = npgbm.predict(X)
    if booster is not None:
        pred = booster.predict(X)
        rep['booster_vs_numpy_maxdiff'] = float(_np.max(_np.abs(pred - pn)))
    else:
        pred = pn
    D['rrk'] = pred
    if globals().get('RRK_DEBUG'):
        globals()['RRK_DEBUG_D'] = D
    cov['feature_nan_share'] = round(float(_np.isnan(X).mean()), 4)
    cov['gl_cand_share'] = round(float(D.gl.notna().mean()), 4)
    # ---- reorder the top 20 (ranks 21-25 unchanged)
    new_rows, n_re, n_r1 = [], 0, 0
    by = {m: g for m, g in D.groupby('mid', sort=False)}
    for mid, ans in zip(orig.molecule_id, orig.smiles):
        lst = ans.split(';')
        _lib = float((globals().get('LIB_MAX') or {}).get(str(mid), 0.0))   # ditygr gate: library hits keep the pipeline order
        if mid in by and _lib >= float(globals().get('LIB_HIT_GATE', 0.87)):
            status[mid] = 'lib_protected'
        elif mid in by:
            g = by[mid]
            assert g.smiles.tolist() == lst[:len(g)]
            order = _np.argsort(-g.rrk.values, kind='stable')
            top = [g.smiles.values[i] for i in order]
            new = top + lst[len(g):]
            assert len(new) == len(lst) and set(new) == set(lst)
            n_re += int(new != lst); n_r1 += int(new[0] != lst[0]); lst = new
            status[mid] = 'reordered' if new != ans.split(';') else 'scored_same_order'
        new_rows.append((mid, ';'.join(lst)))
    out = _pd.DataFrame(new_rows, columns=['molecule_id', 'smiles'])
    assert out.molecule_id.tolist() == SAMPLE_IDS
    assert out.smiles.str.split(';').map(len).between(1, 25).all()
    assert out.smiles.str.split(';').map(lambda a: all(a) and len(set(a)) == len(a)).all()
    assert (out.smiles.str.split(';').map(len) == orig.smiles.str.split(';').map(len)).all()
    tmp = ROOT / 'submission.rrk.tmp'
    out.to_csv(tmp, index=False); _os.replace(tmp, sub_p)
    rep.update(status='applied', molecules_scored=len(by), reordered=n_re, rank1_changed=n_r1,
               molecules=dict(_col.Counter(v.split(':')[0] for v in status.values())), coverage=dict(cov),
               errors=[f'{m}: {v}' for m, v in status.items() if v.startswith('feature_error')][:20],
               seconds=round(_time.time() - t_start, 1))
    return rep


try:
    RRK_REPORT = _rrk_main()
except Exception:
    _tb.print_exc()
    if (ROOT / 'submission_orig.csv').is_file():
        _sh.copyfile(ROOT / 'submission_orig.csv', ROOT / 'submission.csv')
    RRK_REPORT = dict(status='failed_original_kept', error=_tb.format_exc()[-1500:])
(ROOT / 'rrk_report.json').write_text(_json.dumps(RRK_REPORT, indent=2, default=str))
print('RRK REPORT', _json.dumps({k: v for k, v in RRK_REPORT.items() if k != 'error'}, default=str)[:3000], flush=True)
print('RRK DONE molecules', RRK_REPORT.get('molecules_scored', 0), 'reordered', RRK_REPORT.get('reordered', 0),
      'rank1_changed', RRK_REPORT.get('rank1_changed', 0), '| status', RRK_REPORT.get('status'),
      '| coverage', RRK_REPORT.get('coverage'), flush=True)
_final = _pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
assert _final.molecule_id.tolist() == SAMPLE_IDS and _final.smiles.str.split(';').map(len).between(1, 25).all()
