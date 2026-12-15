r"""Port of our config-S GLACIER ensemble into the public 0.464 notebook (amrkhalid124/casmi26-upstream-data-v16 =
dmitriigluzdov 'The Data Behind Spectra to Structures' v16).

Changes to the source notebook (everything else verbatim):
  1. GLACIER ensemble: after their stock GLACIER run, the same [M+H]+ items are scored again by our fine-tuned GLACIER
     ft2 best.pt and last.pt (timsTOF slot 'Unknown', kernel output ditygr/casmi26-glacier-ft2); the three score sets are
     averaged raw (= config S: stock + ft2 best + ft2 last, GL_ENS 'raw').
  2. GL_LAM (their 1.0) -> --gl-lam.
  3. Python 3.13 (browser image): their preflight assert allows 3.13, and the simulator RDKit 2025.3.6 search also takes
     *.whl.ice files (our dataset ditygr/casmi26-rdkit2025-cp313).

python kaggle/tools/make_p464.py <name> [--gl-lam 1.5] [--no-ens]
  -> kaggle/<name>/casmi26-<name>.ipynb + kernel-metadata.json (not pushed)
"""
import argparse
import copy
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'ref_notebooks', 'pub2_amrkhalid124_casmi26-upstream-data-v16')
SRC_NB = os.path.join(SRC, 'casmi26-upstream-data-v16.ipynb')
WRAP = os.path.join(ROOT, 'kaggle', 'nb_src', 'v72', 'c14c.py')
PAIR_SRC = os.path.join(ROOT, 'kaggle', 'nb_src', 'v73', 'c05b.py')
PARALLAX = os.path.join(ROOT, 'ref_notebooks', 'parallax', 'src')   # romantamrazov "Spectral Parallax" (public 0.472) modules

ENS = r'''
    # ---- P464 (ditygr): config-S GLACIER ensemble = stock (above) + fine-tuned ft2 best.pt + ft2 last.pt, raw mean ----
    if P464_GL_ENS and GL_SCORES:
        try:
            _p_members = [(GL_SCORES, 1.0)]
            for _p_k, _p_pat in enumerate(['casmi26-glacier-ft2/**/best.pt', 'casmi26-glacier-ft2/**/last.pt'] + P464_GL_EXTRA):
                _p_it = [dict(it, spectra=[dict(s, instr='Unknown') for s in it['spectra']]) for it in gl_items]
                _p_pk = gl_wrap_pkg(GL_PKG, dict(ce_mode='mean', instr_any=True, adducts=None),
                                    wdir=f'/kaggle/working/gl_wrap_p{_p_k}')
                _p_ck = find(_p_pat)
                _p_GX = gl_fuse.run_gl(_p_pk, _p_it, workdir=f'/kaggle/working/gl_work_p{_p_k}', device='cuda',
                                       budget_s=GL_BUDGET, site='/kaggle/working/ice_site',
                                       wheels=os.path.join(ICE_PKG, 'wheels'), extra_args=['--ckpt', _p_ck, '--any-rdkit'])
                _p_n = sum(1 for v in _p_GX.values() if v and any(x is not None for x in v.values()))
                print('P464 GLACIER member', _p_k, _p_ck, '| molecules scored', _p_n, 'of', len(_p_it), flush=True)
                assert _p_n > 0, 'fine-tuned GLACIER scored no molecule'
                _p_members.append((_p_GX, 1.0))
            _p_merged = 0
            for _m in set().union(*[set(d) for d, _ in _p_members]):
                _ds = [d.get(_m) or {} for d, _ in _p_members]
                _out = {}
                for _c in set().union(*[set(d) for d in _ds]):
                    _vals = [d.get(_c) for d in _ds if d.get(_c) is not None]
                    _out[_c] = float(sum(_vals) / len(_vals)) if _vals else None
                GL_SCORES[_m] = _out; _p_merged += 1
            print('P464 GL_ENS raw mean of', len(_p_members), 'GLACIER members | molecules', _p_merged, '| GL_LAM', GL_LAM, flush=True)
        except Exception as _e:
            print('P464 GL_ENS FAILED -> stock GLACIER only:', repr(_e), flush=True)
'''


BLIND = r'''# ---- P464 BLIND (ditygr v59 GL_BLIND): molecules still without GLACIER scores after H1 + N1 (no real [M+H]+, no
# NH4 / water-loss proxy) are scored by our fine-tuned GLACIER (ft2 best.pt, timsTOF slot) on ALL their spectra (the 10
# test adducts, both modes). They join the N1 set, so the final pass re-ranks them jointly by ICEBERG and GLACIER; an
# empty ICE shell lets that pass see molecules ICEBERG does not cover (negative-only).
P464_BLIND_MIDS = set()
try:
    _pb_all = {str(it['mid']): it for it in ice_fuse.build_ice_input(te, cands, covered_only=False)}
    _pb_items = []
    for _m, _it in _pb_all.items():
        if gl_of(_m):
            continue
        _sp = [dict(_s, adduct=GL_AD_MAP[_s['adduct']], instr='Unknown') for _s in _it['spectra'] if _s.get('adduct') in GL_AD_MAP]
        if _sp:
            _pb_items.append(dict(_it, spectra=_sp))
    _pb_pkg = gl_wrap_pkg(GL_PKG, dict(ce_mode='mean', instr_any=True, adducts=sorted(set(GL_AD_MAP.values()))),
                          wdir='/kaggle/working/gl_wrap_pblind')
    _pb_out = gl_fuse.run_gl(_pb_pkg, _pb_items, workdir='/kaggle/working/gl_work_pblind', device='cuda', budget_s=GL_BUDGET,
                             site='/kaggle/working/ice_site', wheels=os.path.join(ICE_PKG, 'wheels'),
                             extra_args=['--ckpt', find('casmi26-glacier-ft2/**/best.pt'), '--any-rdkit']) if _pb_items else {}
    for _m, _d in _pb_out.items():
        _m = str(_m)
        if _d and any(v is not None for v in _d.values()) and not gl_of(_m):
            GL_SCORES[_m] = _d
            if not (isinstance(ICE_SCORES, dict) and ICE_SCORES.get(_m)):
                ICE_SCORES[_m] = {c: None for c in _d}
            N1_GL_MIDS.add(_m); P464_BLIND_MIDS.add(_m)
    print('P464 BLIND: molecules without GL scores', len(_pb_items), '| now scored by ft2 GLACIER', len(P464_BLIND_MIDS), flush=True)
except Exception as _e:
    print('P464 BLIND FAILED -> their GLACIER coverage only:', repr(_e), flush=True)
'''


NEURAL = r'''# P464 --neural: public "Spectral Parallax" / kozykappa V2 step. The sanpier spectrum-candidate model
# (sanpier/casmi-spectrum-model-v1 final_model.pt, trained on train.parquet) scores every candidate of the FINAL lists
# against every query spectrum (mean of cos / T + fp_w * fp-head dot), then a leader-safe reciprocal-rank fusion:
# rank 1 = leader of 1/(k+b) + w_top/(k+n), ranks 2+ by 1/(k+b) + w_mid/(k+n) (b baseline rank, n neural rank, k 3).
# Same candidate set; a molecule whose spectra or candidates fail keeps its order. Any error: list unchanged.
import glob as _g, importlib.util as _iu, sys as _sys, types as _ty, shutil as _sh, traceback as _tb
import os, json, numpy as np, pandas as pd
P464_NEURAL_W, P464_NEURAL_K = (W_TOP_W_MID), 3.0
P464_NEURAL_CMID = MERGE_MID   # --merge-mid: also write submission_custom.csv (same leader, ranks 2+ at this weight)
try:
    import torch as _t
    _ck = sorted(_g.glob('/kaggle/input/**/casmi_spectrum_model_v1/final_model.pt', recursive=True))
    assert _ck, 'final_model.pt not found'
    _B = os.path.dirname(_ck[0]); _pk = _ty.ModuleType('_p464_neural'); _pk.__path__ = [_B]; _sys.modules['_p464_neural'] = _pk
    for _n in ('features', 'model'):
        _sp = _iu.spec_from_file_location('_p464_neural.' + _n, os.path.join(_B, _n + '.py'))
        _m = _iu.module_from_spec(_sp); _sys.modules[_sp.name] = _m; _sp.loader.exec_module(_m)
    _feat = _sys.modules['_p464_neural.features']; _ncfg = json.load(open(os.path.join(_B, 'config.json')))
    _dev = 'cuda' if _t.cuda.is_available() else 'cpu'
    _net = _sys.modules['_p464_neural.model'].SpectrumCandidateModel(_ncfg).to(_dev)
    _net.load_state_dict(_t.load(_ck[0], map_location=_dev, weights_only=True)['state_dict']); _net.eval()

    def _srank(v):
        o = np.argsort(-np.asarray(v, float), kind='stable'); r = np.empty(len(v), int); r[o] = np.arange(1, len(v) + 1)
        return r

    def _rrf(v, w, k):
        if w == 0:
            return np.arange(len(v))
        return np.argsort(-(1 / (k + np.arange(1, len(v) + 1)) + w / (k + _srank(v))), kind='stable')

    _sub = pd.read_csv('/kaggle/working/submission.csv', dtype=str, keep_default_na=False)
    _sh.copy2('/kaggle/working/submission.csv', '/kaggle/working/submission_pre_neural.csv')
    _q = pd.read_parquet(os.path.join(COMP, 'test.parquet')); _q['molecule_id'] = _q.molecule_id.astype(str)
    _Q = {m: g for m, g in _q.groupby('molecule_id', sort=False)}
    _fpc, _out, _outc, _st = {}, [], [], dict(scored=0, changed=0, top1=0, failed=0)

    @_t.inference_mode()
    def P464_NSCORE(mid, cands):
        """Per candidate of `cands`: (cos mean, fp mean, score mean) over every usable query spectrum of `mid`."""
        _rec = []
        for _r in _Q[str(mid)].itertuples(index=False):
            try:
                _p, _np = _feat.peaks(_r.ms2_mzs, _r.ms2_normalized_intensities, _r.precursor_mz, _ncfg['max_peaks'])
                if _np < _ncfg['min_peaks']:
                    continue
                _mt, _ad = _feat.metadata(_r.precursor_mz, _r.adduct, _r.ionization_mode, _r.collision_energy_ev)
                _rec.append((_p, _np, _mt, _ad))
            except (ValueError, TypeError):
                continue
        if not _rec:
            raise ValueError('no usable spectra')
        for _s in cands:
            if _s not in _fpc:
                _fpc[_s] = _feat.structure(_s, _ncfg['fp_bits'])[-1]
        _F = _t.tensor(np.stack([_fpc[_s] for _s in cands]), device=_dev, dtype=_t.float32)
        _M = _net.encode_molecules(_F); _sc, _cs, _fs = [], [], []
        for _i in range(0, len(_rec), 64):
            _b = _rec[_i:_i + 64]
            _Z, _P = _net.encode_spectra(_t.tensor(np.stack([v[0] for v in _b]), device=_dev),
                                         _t.tensor([v[1] for v in _b], device=_dev, dtype=_t.long),
                                         _t.tensor(np.stack([v[2] for v in _b]), device=_dev),
                                         _t.tensor([v[3] for v in _b], device=_dev, dtype=_t.long))
            _cos, _fp = _Z @ _M.T, _P @ _F.T / _ncfg['fp_bits']
            _sc.append((_cos / _ncfg['temperature'] + _ncfg['fp_score_weight'] * _fp).cpu().numpy())
            _cs.append(_cos.cpu().numpy()); _fs.append(_fp.cpu().numpy())
        _v = np.concatenate(_sc).mean(0); assert np.isfinite(_v).all()
        return np.concatenate(_cs).mean(0), np.concatenate(_fs).mean(0), _v

    P464_NEURAL_FEATS = {}   # mid -> {smiles: (cos, fp, score)} of the pre-neural list (read by --physical)
    if True:
        for _mid, _txt in _sub.itertuples(index=False):
            _c = _txt.split(';')
            try:
                if str(_mid) not in _Q or len(_c) < 2:
                    raise ValueError('not processed')
                _cm, _fm, _v = P464_NSCORE(_mid, _c)
                P464_NEURAL_FEATS[str(_mid)] = {s: (float(a), float(b), float(c)) for s, a, b, c in zip(_c, _cm, _fm, _v)}
                _w0, _w1 = P464_NEURAL_W; _o = _rrf(_v, _w0, P464_NEURAL_K)
                if _w1 != _w0:
                    _o = np.array([int(_o[0])] + [int(i) for i in _rrf(_v, _w1, P464_NEURAL_K) if int(i) != int(_o[0])])
                _new = [_c[i] for i in _o]; _st['scored'] += 1
                _cnew = _new if P464_NEURAL_CMID is None else \
                    [_c[int(_o[0])]] + [_c[int(i)] for i in _rrf(_v, P464_NEURAL_CMID, P464_NEURAL_K) if int(i) != int(_o[0])]
            except Exception as _e:
                _new = _cnew = _c; _st['failed'] += str(_e) != 'not processed'
            assert sorted(_new) == sorted(_c) and sorted(_cnew) == sorted(_c)
            _st['changed'] += _new != _c; _st['top1'] += _new[0] != _c[0]
            _out.append((_mid, ';'.join(_new))); _outc.append((_mid, ';'.join(_cnew)))
    if P464_NEURAL_CMID is not None:
        pd.DataFrame(_outc, columns=['molecule_id', 'smiles']).to_csv('/kaggle/working/submission_custom.csv', index=False)
    pd.DataFrame(_out, columns=['molecule_id', 'smiles']).to_csv('/kaggle/working/submission.csv', index=False)
    print('P464 NEURAL done', P464_NEURAL_W, _dev, _st, flush=True)
except Exception:
    _tb.print_exc(); print('P464 NEURAL FAILED (submission unchanged)', flush=True)
'''


PHYS = r'''# P464 --physical: the two public "Spectral Parallax" 0.472 steps after the neural re-order, their modules unchanged:
# (1) parallax_physical.apply: MetFrag-lite fragment re-scorer (frag_rescore) may put a same-formula contender at rank 1,
#     swap up to 2 adjacent pairs and admit 1 outside candidate at rank 25, each gated by fragment + neural + source votes;
# (2) parallax_tail.apply: evidence-anchored recovery, up to 2 outside candidates at ranks 24-25 (top 23 locked).
# Their inputs are rebuilt here from this notebook's scope (same pipeline family as their frozen run): candidate evidence
# (their export_evidence.export), outside candidates (their outsiders.collect, 20 per molecule) and neural features
# (P464_NSCORE of the neural cell). Any error in a step: the submission before that step is restored.
import os, sys, json, time, shutil, traceback, math
from pathlib import Path
import numpy as np, pandas as pd
P464_PHYS_SRC = PHYS_SOURCES
P464_PHYS_MERGE = MERGE_ON   # --merge-mid: busyaprime "variant M" (public 0.477), merge cell at the end of this cell
_RP = Path('/kaggle/working/p464_phys')
try:
    import psutil as _ps
    _elapsed = time.time() - _ps.Process(os.getpid()).create_time()
except Exception:
    _elapsed = 0.0
_remaining = int(8.4 * 3600 - _elapsed)
P464_PHYS_REPORT = {}
try:
    assert 'P464_NSCORE' in globals() and P464_NEURAL_FEATS, 'neural features missing'
    (_RP / 'variants').mkdir(parents=True, exist_ok=True)
    for _n, _s in P464_PHYS_SRC.items():
        (_RP / _n).write_text(_s)
    sys.path.insert(0, str(_RP))
    shutil.copy2('/kaggle/working/submission.csv', '/kaggle/working/submission_pre_phys.csv')
    shutil.copy2('/kaggle/working/submission.csv', _RP / 'variants/submission_V2.csv')
    shutil.copy2('/kaggle/working/e004_candidate_inputs.json', _RP / 'e004_candidate_inputs.json')
    _pay = json.loads((_RP / 'e004_candidate_inputs.json').read_text())
    _pre = pd.read_csv('/kaggle/working/submission_pre_neural.csv', dtype=str, keep_default_na=False)
    _proc = set(te.molecule_id.astype(str))

    def _fin(v):
        try:
            return float(v) if v is not None and math.isfinite(float(v)) else None
        except (ValueError, TypeError):
            return None

    def _rmap(smis):
        o = {}
        for r, s in enumerate(smis, 1):
            k = metric_identity(s)
            if k is not None:
                o.setdefault(k, r)
        return o

    _ICE = ICE_SCORES if isinstance(ICE_SCORES, dict) else {}
    _rows = []
    for _mid, _ans in _pre.itertuples(index=False):
        _mid = str(_mid); _c = _ans.split(';'); _nf = P464_NEURAL_FEATS.get(_mid)
        _base = BASE.get(_mid, ([], [], 0.))
        _maps = {'main': _rmap(_base[0]), 'prefusion': _rmap(PREFUSION_LISTS.get(_mid, [])),
                 'engine2': _rmap((ENG.get(_mid) or {}).get('smiles', []) if isinstance(ENG, dict) else []),
                 'pubchem': _rmap((PC.get(_mid) or {}).get('pc', []) if isinstance(PC, dict) else [])}
        _ice = _ICE.get(_mid, {}) or {}; _gl = gl_of(_mid) or {}
        for _r, _s in enumerate(_c, 1):
            _id = metric_identity(_s); _k = chem.score_key(_s); _f = (_nf or {}).get(_s)
            _row = dict(molecule_id=_mid, smiles=_s, metric_key=_id[0] if _id else None, baseline_rank=_r,
                        processed=_mid in _proc, library_max=_fin(_base[2]) or 0.,
                        ice=_fin(_ice.get(_s, _ice.get(_k))), gl=_fin(_gl.get(_s, _gl.get(_k))),
                        neural_ok=_f is not None, neural_cos=_f[0] if _f else 0., neural_fp=_f[1] if _f else 0.,
                        neural_score=_f[2] if _f else 0.)
            _row.update({n + '_rank': m.get(_id, 0) for n, m in _maps.items()}); _rows.append(_row)
    _ev = pd.DataFrame(_rows)
    _ev.to_parquet(_RP / 'neural_candidate_features.parquet', index=False)
    te.to_parquet(_RP / 'effective_query_spectra.parquet', index=False)
    # outside candidates: their outsiders.collect (per_molecule 20, max_checks 30), then the same neural features
    _orows = []
    for _mid, _g in _ev[_ev.processed.astype(bool)].groupby('molecule_id', sort=False):
        if _mid not in _pay.get('prefusion', {}):
            continue
        _taken = {k for k in _g.metric_key.tolist() if isinstance(k, str) and k}; _seen = set(_g.smiles)
        _eng = _pay.get('engine2', {}).get(_mid) or {}; _pcl = _pay.get('pubchem', {}).get(_mid) or {}
        _lists = [('fusion_overflow', list(_pay.get('fusion_overflow', {}).get(_mid) or [])),
                  ('engine2', list(_eng.get('smiles') or [])), ('main_tail', list(_pay.get('base_tail', {}).get(_mid) or [])),
                  ('pubchem', list(_pcl.get('pc') or []))]
        _picked = _checks = 0; _mine = []
        for _r in range(max((len(v) for _, v in _lists), default=0)):
            if _picked >= 20 or _checks >= 30:
                break
            for _nm, _vals in _lists:
                if _r >= len(_vals) or _picked >= 20 or _checks >= 30:
                    continue
                _s = str(_vals[_r]).strip()
                if not _s or _s == 'CCO' or _s in _seen:
                    continue
                _seen.add(_s); _checks += 1; _key = metric_identity(_s)
                if _key is None or _key[0] in _taken:
                    continue
                _taken.add(_key[0]); _picked += 1
                _mine.append(dict(molecule_id=_mid, smiles=_s, metric_key=_key[0], source=_nm, source_rank=_r + 1,
                                  baseline_rank=25 + _picked, processed=True))
        if _mine:
            try:
                _cm, _fm, _v = P464_NSCORE(_mid, [d['smiles'] for d in _mine]); _ok = True
            except Exception:
                _cm = _fm = _v = np.zeros(len(_mine)); _ok = False
            for d, a, b, c in zip(_mine, _cm, _fm, _v):
                d.update(neural_ok=_ok, neural_cos=float(a), neural_fp=float(b), neural_score=float(c))
            _orows += _mine
    pd.DataFrame(_orows).to_parquet(_RP / 'outsider_neural_features.parquet', index=False)
    if IS_RERUN:
        _comp = COMP
    else:   # smoke: their coverage check reads test.parquet ids; the smoke copy holds only SMOKE_N molecules
        _comp = str(_RP / 'ids'); os.makedirs(_comp, exist_ok=True)
        _pre[['molecule_id']].to_parquet(os.path.join(_comp, 'test.parquet'), index=False)
    print('P464 PHYSICAL inputs: evidence', len(_ev), 'outsiders', len(_orows), 'remaining s', _remaining, flush=True)
except Exception:
    traceback.print_exc(); print('P464 PHYSICAL FAILED (inputs; neural submission kept)', flush=True)
    _remaining = -1
if _remaining >= 600:
    try:
        import parallax_physical as _pp
        P464_PHYS_REPORT['physical'] = _pp.apply(_RP, _comp, max_seconds=min(1500, _remaining - 300), allow_tail=True, allow_top=True)
        _remaining -= int(P464_PHYS_REPORT['physical'].get('elapsed_seconds', 1500)) + 60
    except Exception:
        traceback.print_exc(); print('P464 PHYSICAL FAILED (overlay; neural submission kept)', flush=True)
        shutil.copy2(_RP / 'variants/submission_V2.csv', _RP / 'submission.csv')
    if _remaining >= 420 and not P464_PHYS_MERGE:
        try:
            import parallax_tail as _ptl
            P464_PHYS_REPORT['recovery'] = _ptl.apply(_RP, max_seconds=min(1200, _remaining - 240))
        except Exception:
            traceback.print_exc(); print('P464 PHYSICAL FAILED (recovery; overlay submission kept)', flush=True)
            shutil.copy2(_RP / 'submission_recovery0472_control.csv', _RP / 'submission.csv')
    _fin_df = pd.read_csv(_RP / 'submission.csv', dtype=str, keep_default_na=False)
    _ref = pd.read_csv('/kaggle/working/submission_pre_phys.csv', dtype=str, keep_default_na=False)
    assert _fin_df.molecule_id.tolist() == _ref.molecule_id.tolist()
    assert _fin_df.smiles.str.split(';').map(len).between(1, 25).all()
    shutil.copy2(_RP / 'submission.csv', '/kaggle/working/submission.csv')
    print('P464 PHYSICAL done', json.dumps(P464_PHYS_REPORT, default=str)[:1500], flush=True)
elif _remaining >= 0:
    print('P464 PHYSICAL skipped: runtime budget', _remaining, flush=True)


def pxm_merge(physical, v2, custom):
    """busyaprime variant M, verbatim rule: P = fragment check output on the V2 order, V = V2, C = custom order.
    Merged only when V[0] == C[0] and P holds C's candidates; a leader move gives [P[0], V[0]] + rest of C, else C."""
    assert list(physical.columns) == list(v2.columns) == list(custom.columns) == ['molecule_id', 'smiles']
    assert physical.molecule_id.tolist() == v2.molecule_id.tolist() == custom.molecule_id.tolist(), 'row order differs'
    rows = []
    counts = dict(rows=0, merged=0, leader_moves=0, skipped={}, skipped_leader_moves=0)
    for mid, ps, vs, cs in zip(custom.molecule_id, physical.smiles, v2.smiles, custom.smiles):
        p, v, c = ps.split(';'), vs.split(';'), cs.split(';')
        counts['rows'] += 1
        text = cs
        if v[0] != c[0]:
            reason = 'v2_custom_leader_differs'
        elif sorted(p) != sorted(c):
            reason = 'candidate_set_differs'
        else:
            reason = None
        if reason:
            counts['skipped'][reason] = counts['skipped'].get(reason, 0) + 1
            counts['skipped_leader_moves'] += int(p[0] != v[0])
        else:
            counts['merged'] += 1
            if p[0] != v[0]:
                new = [p[0], v[0]] + [s for s in c if s not in (p[0], v[0])]
                assert sorted(new) == sorted(c) and len(set(new)) == len(new), mid
                text = ';'.join(new)
                counts['leader_moves'] += 1
        rows.append((mid, text))
    return pd.DataFrame(rows, columns=['molecule_id', 'smiles']), counts


if P464_PHYS_MERGE:
    _W = '/kaggle/working/'
    try:
        _pf = pd.read_csv(_W + 'submission.csv', dtype=str, keep_default_na=False)
        _vf = pd.read_csv(_W + ('submission_pre_phys.csv' if os.path.exists(_W + 'submission_pre_phys.csv') else 'submission.csv'),
                          dtype=str, keep_default_na=False)
        _cf = pd.read_csv(_W + 'submission_custom.csv', dtype=str, keep_default_na=False)
        _mf, _mc = pxm_merge(_pf, _vf, _cf)
        assert _mf.smiles.str.split(';').map(len).between(1, 25).all()
        assert _mf.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
        _mf.to_csv(_W + 'submission.csv', index=False)
        print('P464 MERGE done (ranks 2+ at', P464_NEURAL_CMID, ')', json.dumps(_mc), flush=True)
    except Exception:
        traceback.print_exc(); print('P464 PHYSICAL FAILED (merge; custom order restored)', flush=True)
        try:
            shutil.copy2(_W + 'submission_custom.csv', _W + 'submission.csv')
        except Exception:
            traceback.print_exc()
'''


def edit(src, old, new):
    assert src.count(old) == 1, (old[:80], src.count(old))
    return src.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--gl-lam', type=float, default=1.5)
    ap.add_argument('--no-ens', action='store_true')
    ap.add_argument('--no-rank2', action='store_true')   # their rank-2 overlay runs with an empty engine-2 list (no move)
    ap.add_argument('--blind', action='store_true')      # our GL_BLIND: ft2 GLACIER for molecules still without GL scores
    ap.add_argument('--pair', type=float, default=0.0)   # our engine-2 pair-LambdaRank tail (v45; S uses 0.15)
    ap.add_argument('--alpha', type=float, default=0.6)  # engine-2 weight in their 2-engine RRF fusion (source 0.6)
    ap.add_argument('--pop-scale', type=float, default=1.0)  # x POP_LAM (PubChem prior, scales all its bonuses) and POOLPOP_MU
    ap.add_argument('--extra-ckpt', action='append', default=[],   # more GLACIER members: 'kernel_slug:glob pattern'
                    help="e.g. ditygr/casmi26-glacier-ft8:casmi26-glacier-ft8/**/best.pt")
    ap.add_argument('--ice-all', action='store_true')   # final pass: ICEBERG joint with GLACIER for EVERY molecule (not only N1)
    ap.add_argument('--gen-n', type=int, default=6)   # engine-1 class-3 generator parents GEN_N_ANALOG (source 6)
    ap.add_argument('--neural', default='')   # 'W_TOP:W_MID': sanpier neural RRF re-order of the final lists (public V2 0.25:0.5)
    ap.add_argument('--physical', action='store_true')   # + public Parallax 0.472 fragment overlay and tail recovery
    ap.add_argument('--merge-mid', type=float, default=None)   # busyaprime variant M (public 0.477): with --physical,
    # keep only the overlay's leader moves (made on the --neural order) on a ranks-2+ order at this weight; no recovery
    a = ap.parse_args()
    nb = json.load(open(SRC_NB, encoding='utf-8'))
    cells = nb['cells']
    code = lambda i: ''.join(cells[i]['source'])

    def put(i, s):
        cells[i]['source'] = s.splitlines(keepends=True)

    i25 = next(i for i, c in enumerate(cells) if 'def simulator_rdkit_wheel' in ''.join(c['source']))
    put(i25, edit(code(i25), "external = sorted(glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl', recursive=True))",
                  "external = sorted(glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl', recursive=True) +   # P464: + .whl.ice\n"
                  "                      glob.glob('/kaggle/input/**/rdkit-2025.3.6-*.whl.ice', recursive=True))"))
    i27 = next(i for i, c in enumerate(cells) if "python_version_tuple()[:2] == ('3', '12')" in ''.join(c['source']))
    put(i27, edit(code(i27), "assert platform.python_version_tuple()[:2] == ('3', '12')",
                  "assert platform.python_version_tuple()[:2] in (('3', '12'), ('3', '13'))   # P464: browser image is 3.13"))
    if a.no_rank2:
        i52 = next(i for i, c in enumerate(cells) if 'def _rank2_overlay(scope):' in ''.join(c['source']))
        put(i52, edit(code(i52), "engine = scope['ENG'] if isinstance(scope.get('ENG'), dict) else {}",
                      "engine = {}   # P464 --no-rank2: overlay kept for the audit cells, but it moves nothing"))
    if a.ice_all:
        i51 = next(i for i, c in enumerate(cells) if 'def _factorial_entry(scope):' in ''.join(c['source']))
        put(i51, edit(code(i51), 'ice if ice_fallback and mid in scope.get("N1_GL_MIDS", set()) else {}',
                      '(ice if ice_fallback else {})'))   # inline: a comment here would cut the rest of the list line
        put(i51, edit(code(i51), 'def _factorial_entry(scope):\n',
                      '# P464 --ice-all: the final pass re-ranks EVERY molecule jointly by ICEBERG and GLACIER (source: N1 only)\n'
                      'def _factorial_entry(scope):\n'))
    if a.pop_scale != 1.0:
        i25p = next(i for i, c in enumerate(cells) if 'POP_LAM, POP_UNION = 0.15, 200' in ''.join(c['source']))
        put(i25p, edit(code(i25p), 'POP_LAM, POP_UNION = 0.15, 200',
                       f'POP_LAM, POP_UNION = {0.15 * a.pop_scale!r}, 200   # P464 --pop-scale {a.pop_scale}'))
        i38 = next(i for i, c in enumerate(cells) if 'POOLPOP_MU = 0.15\n' in ''.join(c['source']))
        put(i38, edit(code(i38), 'POOLPOP_MU = 0.15\n', f'POOLPOP_MU = {0.15 * a.pop_scale!r}   # P464 --pop-scale {a.pop_scale}\n'))
    if a.gen_n != 6:
        i37 = next(i for i, c in enumerate(cells) if 'GEN_N_ANALOG = 6\n' in ''.join(c['source']))
        put(i37, edit(code(i37), 'GEN_N_ANALOG = 6\n', f'GEN_N_ANALOG = {a.gen_n}   # P464 --gen-n (source 6)\n'))
    if a.alpha != 0.6:
        i44 = next(i for i, c in enumerate(cells) if ''.join(c['source']).startswith('ALPHA, KRR = 0.6, 3.0\n'))
        put(i44, edit(code(i44), 'ALPHA, KRR = 0.6, 3.0\n', f'ALPHA, KRR = {a.alpha!r}, 3.0   # P464 --alpha (source 0.6)\n'))
    if a.pair > 0:
        c05b = open(PAIR_SRC, encoding='utf-8').read()
        c05b = c05b[:c05b.index("print('v45 engine patch ready")]
        assert 'def ENG_PATCH(files):' in c05b and 'ENG_RUNNER_V45 = ' in c05b
        i31 = next(i for i, c in enumerate(cells) if 'ENG_FILES = {' in ''.join(c['source']))
        s31 = code(i31)
        eng_line = next(l for l in s31.splitlines(keepends=True) if l.startswith('ENG_FILES = {'))
        run_line = next(l for l in s31.splitlines(keepends=True) if l.startswith("open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write("))
        assert "E.RANK.SEEDS = (0, 1); E.CFG.N_ANALOG = 200" in run_line
        s31 = edit(s31, eng_line, eng_line + 'ENG_FILES = ENG_PATCH(ENG_FILES)   # P464 --pair: ditygr v45 pair-LambdaRank engine patch\n')
        s31 = edit(s31, run_line, "open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write(ENG_RUNNER_V45)   # P464 --pair: runner with pair tail\n")
        put(i31, s31)
        pc = copy.deepcopy(cells[i31]); pc['outputs'] = []; pc['execution_count'] = None; pc['id'] = 'p464-pair'
        pc['source'] = ('# P464 --pair: ditygr v45 engine-2 pair-LambdaRank tail (public "V44 PairTail Locked Top1"), from v73 c05b;\n'
                        "# rank blend (1 - w) rank(blend) + w rank(pair), the blend top-1 stays first.\n" + c05b +
                        f"os.environ['CASMI_ENG_PAIR_W'] = '{a.pair}'\nprint('P464 pair LambdaRank tail weight', {a.pair}, flush=True)\n"
                        ).splitlines(keepends=True)
        cells.insert(i31, pc)
    i40 = next(i for i, c in enumerate(cells) if 'GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}' in ''.join(c['source']))
    s = code(i40)
    s = edit(s, "changed_vs_ice_top1=0), 1.0, 4000\n", f"changed_vs_ice_top1=0), {a.gl_lam!r}, 4000   # P464: GL_LAM (source 1.0)\n"
             f"P464_GL_ENS = {not a.no_ens}\nP464_GL_EXTRA = {[e.split(':', 1)[1] for e in a.extra_ckpt]!r}\n")
    anchor = ("    meta_f = '/kaggle/working/gl_work/gl_out.json.meta.json'\n"
              "    print('GL meta', open(meta_f).read()[:1500] if os.path.exists(meta_f) else 'missing')\n")
    s = edit(s, anchor, anchor + ENS)
    if a.blind:
        gl_of_def = ("def gl_of(m):\n"
                     "    g = GL_SCORES.get(str(m), {}) if isinstance(GL_SCORES, dict) else {}\n"
                     "    return g if isinstance(g, dict) and any(v is not None for v in g.values()) else {}\n")
        s = edit(s, gl_of_def, gl_of_def + BLIND)
    put(i40, s)
    wrap = '# P464: GLACIER runner wrapper from ditygr v72 c14c (fine-tuned checkpoint + timsTOF slot)\n' + \
        'import os, json\n' + open(WRAP, encoding='utf-8').read()
    new = copy.deepcopy(cells[i40]); new['source'] = wrap.splitlines(keepends=True)
    new['outputs'] = []; new['execution_count'] = None; new['id'] = 'p464-glwrap'
    cells.insert(i40, new)
    if a.neural:
        w_top, w_mid = (float(x) for x in a.neural.split(':'))
        nc = copy.deepcopy(cells[i40]); nc['outputs'] = []; nc['execution_count'] = None; nc['id'] = 'p464-neural'
        nc['source'] = NEURAL.replace('W_TOP_W_MID', f'{w_top!r}, {w_mid!r}').replace(
            'MERGE_MID', repr(a.merge_mid)).splitlines(keepends=True)
        cells.append(nc)
    if a.physical:
        assert a.neural, '--physical needs --neural (it reads the neural features)'
    if a.merge_mid is not None:
        assert a.physical, '--merge-mid needs --physical'
    if a.physical:
        srcs = {dst: open(os.path.join(PARALLAX, f), encoding='utf-8').read() for dst, f in
                (('frag_rescore.py', 'cell5__physical.py'), ('parallax_physical.py', 'cell5__post.py'),
                 ('parallax_tail.py', 'cell8__RECOVERY_SOURCE.py'))}
        pc = copy.deepcopy(cells[i40]); pc['outputs'] = []; pc['execution_count'] = None; pc['id'] = 'p464-physical'
        pc['source'] = PHYS.replace('MERGE_ON', repr(a.merge_mid is not None)).replace(
            'PHYS_SOURCES', repr(srcs)).splitlines(keepends=True)
        cells.append(pc)
    clean =copy.deepcopy(cells[i40]); clean['outputs'] = []; clean['execution_count'] = None; clean['id'] = 'p464-clean'
    clean['source'] = ("# P464: keep the notebook output small (thousands of work files make Kaggle's output listing fail with 429):\n"
                       "# remove every working sub-folder at the very end; top-level files (submission.csv, reports) stay.\n"
                       "import os as _o, shutil as _s\n"
                       "for _d in _o.listdir('/kaggle/working'):\n"
                       "    _p = _o.path.join('/kaggle/working', _d)\n"
                       "    if _o.path.isdir(_p) and not _o.path.islink(_p):\n"
                       "        _s.rmtree(_p, ignore_errors=True)\n"
                       "print('P464 cleanup: working dir', sorted(_o.listdir('/kaggle/working')))\n").splitlines(keepends=True)
    cells.append(clean)
    head = copy.deepcopy(cells[0]); head['cell_type'] = 'markdown'; head.pop('outputs', None); head.pop('execution_count', None)
    head['id'] = 'p464-head'
    head['source'] = [f'# ditygr {a.name}: public 0.464 notebook + our GLACIER\n\n',
                      'Source: amrkhalid124/casmi26-upstream-data-v16 (= dmitriigluzdov "The Data Behind Spectra to Structures" v16, '
                      'public LB 0.464), all credits and licences below unchanged. Our change: the GLACIER scores are the raw '
                      'mean of the stock GLACIER and our fine-tuned GLACIER (ditygr/casmi26-glacier-ft2 best.pt + last.pt, '
                      f'timsTOF slot), GLACIER weight {a.gl_lam} (source 1.0){"" if not a.no_ens else ", ensemble OFF"}'
                      f'{", rank-2 overlay OFF" if a.no_rank2 else ""}'
                      f'{", + fine-tuned GLACIER for molecules without GLACIER scores (blind)" if a.blind else ""}'
                      f'{f", + engine-2 pair-LambdaRank tail weight {a.pair}" if a.pair > 0 else ""}'
                      f'{f", fusion ALPHA {a.alpha} (source 0.6)" if a.alpha != 0.6 else ""}'
                      f'{f", popularity weights x{a.pop_scale}" if a.pop_scale != 1.0 else ""}'
                      f'{f", class-3 generator parents {a.gen_n} (source 6)" if a.gen_n != 6 else ""}'
                      f'{f", + sanpier/casmi-spectrum-model-v1 neural RRF re-order {a.neural} (public Spectral Parallax V2)" if a.neural else ""}'
                      f'{", + Parallax MetFrag-lite overlay and evidence-anchored tail recovery (public 0.472)" if a.physical and a.merge_mid is None else ""}'
                      f'{f", + busyaprime variant M (public 0.477): Parallax overlay leader moves on ranks 2+ at neural weight {a.merge_mid}" if a.merge_mid is not None else ""}.\n']
    cells.insert(0, head)
    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'] = []; c['execution_count'] = None
    out = os.path.join(ROOT, 'kaggle', a.name)
    os.makedirs(out, exist_ok=True)
    slug = f'casmi26-{a.name}'
    json.dump(nb, open(os.path.join(out, f'{slug}.ipynb'), 'w', encoding='utf-8', newline='\n'), indent=1, ensure_ascii=False)
    meta = json.load(open(os.path.join(SRC, 'kernel-metadata.json'), encoding='utf-8'))
    meta.pop('id_no', None)
    meta.update(id=f'ditygr/{slug}', title=slug.replace('-', ' '), code_file=f'{slug}.ipynb', is_private=True)
    meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'ditygr/casmi26-rdkit2025-cp313'})
    if a.neural:
        meta['dataset_sources'] = sorted(set(meta['dataset_sources']) | {'sanpier/casmi-spectrum-model-v1'})
    meta['kernel_sources'] = sorted(set(meta.get('kernel_sources') or []) | {'ditygr/casmi26-glacier-ft2'}
                                    | {e.split(':', 1)[0] for e in a.extra_ckpt})
    json.dump(meta, open(os.path.join(out, 'kernel-metadata.json'), 'w', encoding='utf-8'), indent=2)
    print('built', out, '| GL_LAM', a.gl_lam, '| ens', not a.no_ens, '| rank2', not a.no_rank2, '| cells', len(cells))


if __name__ == '__main__':
    main()
