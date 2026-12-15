"""R5_SWAPBENCH stage 1: run jnliang's 4 neural scorers (V10 2-seed, V9, V7-CrossPhys, V11 2-ckpt) on CPU
over the bench_npc top-25 candidates. Verbatim port of the e160 cell's steps 3A-3D
(analysis/outside/p531s_decoded/cell_37_dec0.py lines 353-699), restructured per molecule for resumability
(results are per (mid, smiles) and independent across molecules; only the shared caches carry over, order-free).

Output: analysis/deepseek/r5bench/scores_jnliang4_bench_npc.json
  {mid: {smiles: [v10, v9, cp, v11] | null}}  (null = the deployed 'unscored' value)
Plus timings: analysis/deepseek/r5bench/scores_jnliang4_timings.json
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5bench_base as B  # noqa: E402

V10D = os.path.join(REPO, 'ext', 'jnliang__casmi26-scorer-v10-fwdfrag')
V9D = os.path.join(REPO, 'ext', 'jnliang__casmi26-scorer-v9-fwdfrag')
CPD = os.path.join(REPO, 'ext', 'jnliang__casmi26-scorer-v7-crossphys')
XID = os.path.join(REPO, 'ext', 'jnliang__casmi26-scorer-v7-xinst')
V11D = os.path.join(REPO, 'ext', 'jnliang__casmi26-scorer-v11-isomercross')

# same sys.path insert order as the notebook: v11, v10, v9, cp, xinst (each insert(0) -> final order xinst..v11)
for _p in (V11D, V10D, V9D, CPD, XID):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import numpy as np  # noqa: E402
from collections import defaultdict as _dd  # noqa: E402
from rdkit import Chem as _Chem, RDLogger as _RDLogger  # noqa: E402
from rdkit.Chem import rdMolDescriptors as _rdmd  # noqa: E402
_RDLogger.DisableLog('rdApp.*')

import magma_v2_kit as _mk  # noqa: E402
import v6_phys_kit as _v6k  # noqa: E402
import v7_xinst_kit as _v7k  # noqa: E402
import v7_crossphys_kit as _v7c  # noqa: E402
import v9_fwdfrag_kit as _v9k  # noqa: E402
import v10_fwdfrag_kit as _v10k  # noqa: E402
import v11_isomer_crossphys_kit as _v11k  # noqa: E402

DEV = 'cpu'
_P_CP = 48


def load_nets():
    nets = {}
    t0 = time.time()

    def _freeze(net):
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net

    nets['v10'] = []
    for name in ('final_v10_fwdfrag.pt', 'best_validation_v10_fwdfrag.pt'):
        p = os.path.join(V10D, name)
        if not os.path.isfile(p):
            continue
        ck = torch.load(p, map_location=DEV, weights_only=False)
        net = _v10k.V10TimsFwdFragGPS(ck['cfg']).to(DEV)
        net.load_state_dict(ck['state_dict'], strict=True)
        nets['v10'].append(_freeze(net))
    assert nets['v10'], 'no v10 checkpoints'
    ck = torch.load(os.path.join(V9D, 'final_v9_fwdfrag.pt'), map_location=DEV, weights_only=False)
    nets['v9'] = _v9k.V9TimsFwdFrag(ck['cfg']).to(DEV)
    nets['v9'].load_state_dict(ck['state_dict'], strict=True)
    _freeze(nets['v9'])
    gck = torch.load(os.path.join(XID, 'v7_g_xinst_final', 'final_model.pt'), map_location=DEV, weights_only=True)
    nets['gnet'] = _v7k.V7GraphXInst(gck['cfg']).to(DEV)
    nets['gnet'].load_state_dict(gck['state_dict'], strict=True)
    _freeze(nets['gnet'])
    cpck = torch.load(os.path.join(CPD, 'final_crossphys.pt'), map_location=DEV, weights_only=False)
    nets['cphead'] = _v7c.V7CrossPhysHead(**cpck['cfg']).to(DEV)
    nets['cphead'].load_state_dict(cpck['state_dict'], strict=True)
    _freeze(nets['cphead'])
    nets['v11'] = []
    for name, w in (('best_validation_v11_isomercross.pt', 0.60), ('final_v11_isomercross.pt', 0.40)):
        p = os.path.join(V11D, name)
        if not os.path.isfile(p):
            continue
        ck = torch.load(p, map_location=DEV, weights_only=False)
        net = _v11k.V11MultiSpecIsomerCrossPhys(ck['cfg']).to(DEV)
        net.load_state_dict(ck['state_dict'], strict=True)
        nets['v11'].append((_freeze(net), w))
    assert nets['v11'], 'no v11 checkpoints'
    print(f'nets loaded in {time.time()-t0:.1f}s: v10 x{len(nets["v10"])}, v9, cp, v11 x{len(nets["v11"])}', flush=True)
    return nets


def bench_rows(spectra):
    """bench spectrum dicts -> parquet-row-like objects the e160 code reads."""
    rows = []
    for sp in spectra:
        rows.append(SimpleNamespace(
            precursor_mz=float(sp['prec']),
            ms2_mzs=[float(x) for x in sp['mz']],
            ms2_normalized_intensities=[float(x) for x in sp['it']],
            adduct=str(sp.get('adduct') or ''),
            ionization_mode=str(sp.get('mode') or ''),
            collision_energy_ev=sp.get('ce_ev'),
        ))
    return rows


def run_molecule(mid, cands, rows, nets, C, formula_of):
    """One molecule through steps 3A-3D (the notebook runs these under torch.inference_mode(); replicated).
    Returns ({smiles: [v10, v9, cp, v11]|None}, timing dict)."""
    tm = {}
    with torch.inference_mode():
        _gs, _vg = [], []
        for _s in cands:
            _g = C['gcache'].get(_s)
            if _g is None:
                _gs.append(C['dummy_g'])
                _vg.append(False)
            else:
                _gs.append(_g)
                _vg.append(True)
        if sum(_vg) < 2:
            return {s: None for s in cands}, tm
        K = len(cands)

        # ---- 3A. V10, 2 seeds averaged ----
        t = time.time()
        v10_acc = {}
        for net in nets['v10']:
            _gb = _v6k.collate_graphs(_gs, torch.device(DEV))
            _H10, _av10, _gm10, _adj10, _ae10 = net.encode_graphs(_gb, edge_drop=0.0)
            _Ag10 = _H10.shape[1]
            _mr_l, _ff_l, _fm_l, _el_l, _fn_l = [], [], [], [], []
            for _s in cands:
                _fi10 = C['fcache'].get(_s)
                if _fi10 is not None and len(_fi10['mass']) > 255:
                    if _s not in C['fcache255']:
                        C['fcache255'][_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=255, return_masks=True)
                    _fi10 = C['fcache255'][_s]
                _mr, _ff, _fm, _fn = _v10k.build_frag_tensors_v10(_fi10, max_atoms=_Ag10, max_frags=256)
                _mr_l.append(_mr)
                _ff_l.append(_ff)
                _fm_l.append(_fm)
                _el_l.append(C['elcache'][_s])
                _fn_l.append(_fn)
            _max_k = max(max(_fn_l), 1)
            _mret_t = torch.zeros((K, _max_k, _Ag10), dtype=torch.float32)
            _fft_t = torch.zeros((K, _max_k, 11), dtype=torch.float32)
            _fvt_t = torch.zeros((K, _max_k), dtype=torch.bool)
            for _ci in range(K):
                _fn = _fn_l[_ci]
                if _fn > 0:
                    _mret_t[_ci, :_fn, :_Ag10] = torch.from_numpy(_mr_l[_ci][:, :_Ag10])
                    _fft_t[_ci, :_fn] = torch.from_numpy(_ff_l[_ci])
                    _fvt_t[_ci, :_fn] = True
            _cgroups = _dd(list)
            for _r in rows:
                try:
                    _prec = float(_r.precursor_mz)
                    if not np.isfinite(_prec) or _prec <= 0:
                        continue
                    _mz = _v6k.array_value(_r.ms2_mzs).astype(np.float64)
                    _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(np.float64)
                    if len(_mz) != len(_it) or len(_mz) < 2:
                        continue
                    _ad = str(getattr(_r, 'adduct', '') or '')
                    _aid = _v6k.adduct_to_index(_ad)
                    _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                    _pol_i = 1 if _pol_f >= 0.0 else -1
                    _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                    _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
                except Exception:
                    continue
            if not _cgroups:
                continue
            _sc10_tot = np.zeros(K, dtype=np.float64)
            _nsp10 = 0
            for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                _, _ch_act = _v10k.get_ion_channel_offsets_v10(_ad, _pol_i)
                _c10 = net.encode_condition(
                    torch.full((K,), _aid, dtype=torch.long),
                    torch.full((K,), float(_cer), dtype=torch.float32),
                    torch.full((K,), float(_cki), dtype=torch.float32),
                    torch.full((K,), float(_pol_i), dtype=torch.float32),
                    torch.ones((K,), dtype=torch.float32),
                    torch.full((K,), float(_prr), dtype=torch.float32),
                )
                _p10 = net.predict_from_graph_tokens(
                    _H10, _av10, _gm10, _adj10, _ae10, _mret_t, _fft_t, _fvt_t, _c10,
                    torch.from_numpy(_ch_act).unsqueeze(0).expand(K, -1))
                _p10_np = _p10.float().cpu().numpy()
                _fg_l = [_v10k.compute_frag_channel_gate(_mr_l[_ci], _el_l[_ci], _ch_act)[0] if _fn_l[_ci] > 0 else None for _ci in range(K)]
                for _mz, _it, _prec in _spl:
                    for _ci in range(K):
                        if _fn_l[_ci] == 0:
                            continue
                        _, _c75, _, _ = _v10k.score_forward_v10_multi_metric(
                            _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _fg_l[_ci], _p10_np[_ci, :_fn_l[_ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                        _sc10_tot[_ci] += _c75
                    _nsp10 += 1
            if _nsp10 > 0:
                for _i, _s in enumerate(cands):
                    if _vg[_i]:
                        v10_acc[_s] = v10_acc.get(_s, 0.0) + float(_sc10_tot[_i] / _nsp10) / len(nets['v10'])
                    elif _s not in v10_acc:
                        v10_acc[_s] = None
        tm['v10'] = time.time() - t

        # ---- 3B. V9 ----
        t = time.time()
        v9_out = {}
        net = nets['v9']
        _gb = _v6k.collate_graphs(_gs, torch.device(DEV))
        _H9, _av9, _gm9, _adj9 = net.encode_graphs(_gb, edge_drop=0.0)
        _Ag9 = _H9.shape[1]
        _mr_l, _ff_l, _fm_l, _fn_l = [], [], [], []
        for _s in cands:
            _fi9 = C['fcache'].get(_s)
            if _fi9 is not None and len(_fi9['mass']) > 256:
                if _s not in C['fcache256']:
                    C['fcache256'][_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=256, return_masks=True)
                _fi9 = C['fcache256'][_s]
            _mr, _ff, _fm, _fn = _v9k.build_frag_tensors_from_finfo(_fi9, max_atoms=_Ag9, max_frags=256)
            _mr_l.append(_mr)
            _ff_l.append(_ff)
            _fm_l.append(_fm)
            _fn_l.append(_fn)
        _max_k = max(max(_fn_l), 1)
        _mret_t = torch.zeros((K, _max_k, _Ag9), dtype=torch.float32)
        _fft_t = torch.zeros((K, _max_k, 10), dtype=torch.float32)
        _fvt_t = torch.zeros((K, _max_k), dtype=torch.bool)
        for _ci in range(K):
            _fn = _fn_l[_ci]
            if _fn > 0:
                _mret_t[_ci, :_fn, :_Ag9] = torch.from_numpy(_mr_l[_ci][:, :_Ag9])
                _fft_t[_ci, :_fn] = torch.from_numpy(_ff_l[_ci])
                _fvt_t[_ci, :_fn] = True
        _cgroups = _dd(list)
        for _r in rows:
            try:
                _prec = float(_r.precursor_mz)
                if not np.isfinite(_prec) or _prec <= 0:
                    continue
                _mz = _v6k.array_value(_r.ms2_mzs).astype(np.float64)
                _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(np.float64)
                if len(_mz) != len(_it) or len(_mz) < 2:
                    continue
                _ad = str(getattr(_r, 'adduct', '') or '')
                _aid = _v6k.adduct_to_index(_ad)
                _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad)
                _pol_i = 1 if _pol_f >= 0.0 else -1
                _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                _cgroups[(_ad, _aid, round(float(_cev) / 5.0) * 5.0, int(_cek > 0.5), _pol_i, round(_prec, 1))].append((_mz, _it, _prec))
            except Exception:
                continue
        if _cgroups:
            _sc9_tot = np.zeros(K, dtype=np.float64)
            _nsp9 = 0
            for (_ad, _aid, _cer, _cki, _pol_i, _prr), _spl in _cgroups.items():
                _, _ch_act = _v9k.get_ion_channel_offsets(_ad, _pol_i)
                _c9 = net.encode_condition(
                    torch.full((K,), _aid, dtype=torch.long),
                    torch.full((K,), float(_cer), dtype=torch.float32),
                    torch.full((K,), float(_cki), dtype=torch.float32),
                    torch.full((K,), float(_pol_i), dtype=torch.float32),
                    torch.ones((K,), dtype=torch.float32),
                    torch.full((K,), float(_prr), dtype=torch.float32),
                )
                _p9 = net.predict_from_graph_tokens(_H9, _av9, _gm9, _adj9, _mret_t, _fft_t, _fvt_t, _c9,
                                                    torch.from_numpy(_ch_act).unsqueeze(0).expand(K, -1))
                _p9_np = _p9.float().cpu().numpy()
                for _mz, _it, _prec in _spl:
                    for _ci in range(K):
                        if _fn_l[_ci] == 0:
                            continue
                        _c75, _, _ = _v9k.score_forward_merged_stein_scott(
                            _mz, _it, _prec, _pol_i, _ad, _fm_l[_ci], _p9_np[_ci, :_fn_l[_ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                        _sc9_tot[_ci] += _c75
                    _nsp9 += 1
            if _nsp9 > 0:
                v9_out = {_s: (float(_sc9_tot[_i] / _nsp9) if _vg[_i] else None) for _i, _s in enumerate(cands)}
        tm['v9'] = time.time() - t

        # ---- 3C. V7-CrossPhys ----
        t = time.time()
        cp_out = {}
        _vrecs48 = []
        for _r in rows:
            try:
                _prec = float(_r.precursor_mz)
                if not np.isfinite(_prec) or _prec <= 0:
                    continue
                _mz = _v6k.array_value(_r.ms2_mzs).astype(np.float64)
                _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(np.float64)
                if len(_mz) != len(_it) or len(_mz) < 3:
                    continue
                _add = str(getattr(_r, 'adduct', '') or '')
                _pol_f = _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _add)
                _pol_i = 1 if _pol_f >= 0.0 else -1
                _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                _meta4 = _v6k.build_meta_v4(_prec, _cev, _cek, _pol_f)
                _aid = _v6k.adduct_to_index(_add)
                _m48, _i48 = _mz, _it
                if len(_m48) > _P_CP:
                    _top = np.argsort(-_i48)[:_P_CP]
                    _top.sort()
                    _m48, _i48 = _m48[_top], _i48[_top]
                _L48 = len(_m48)
                _pk48 = np.zeros((_P_CP, 4), dtype=np.float32)
                if _L48 > 0:
                    _pk48[:_L48, 0] = (_m48 / 1000.0).astype(np.float32)
                    _pk48[:_L48, 1] = np.sqrt(np.clip(_i48, 0.0, 1.0)).astype(np.float32)
                    _pk48[:_L48, 2] = (np.log1p(100.0 * np.clip(_i48, 0.0, 1.0)) / np.log1p(100.0)).astype(np.float32)
                    _pk48[:_L48, 3] = (np.maximum(0.0, _prec - _m48) / 1000.0).astype(np.float32)
                _vrecs48.append((_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add))
                if len(_vrecs48) >= 16:
                    break
            except Exception:
                continue
        if _vrecs48:
            gnet, cphead = nets['gnet'], nets['cphead']
            _gb = _v6k.collate_graphs(_gs, torch.device(DEV))
            _ha, _av, _, _, _ = _v7c.extract_v7g_graph_tokens(gnet, _gb)
            _ha_f = _ha.float()
            _Ag = _ha_f.shape[1]
            _unseen_f = [s for s in cands if s not in C['ftcache']]
            if _unseen_f:
                _ft_arr, _ = _v6k.parse_formula_targets([formula_of(s) for s in _unseen_f])
                for _si, _ss in enumerate(_unseen_f):
                    C['ftcache'][_ss] = _ft_arr[_si]
            _ft_c = torch.from_numpy(np.stack([C['ftcache'][s] for s in cands], axis=0)).to(torch.float32)
            _x4 = torch.from_numpy(np.stack([v[0] for v in _vrecs48]))
            _l4 = torch.tensor([v[1] for v in _vrecs48], dtype=torch.long)
            _m4 = torch.from_numpy(np.stack([v[2] for v in _vrecs48]))
            _a4 = torch.tensor([v[3] for v in _vrecs48], dtype=torch.long)
            _hp_b, _pv_b, _, _, _, _fp_b, _ql_b = _v7c.extract_v7g_tokens(gnet, _x4, _l4, _m4, _a4)
            _wq4 = torch.softmax(_ql_b.float(), dim=0).cpu().numpy()
            _sccp = np.zeros(K, dtype=np.float64)
            for _bi, (_pk48, _L48, _meta4, _aid, _m48, _i48, _prec, _pol_i, _add) in enumerate(_vrecs48):
                _fl1 = (_fp_b[_bi:_bi + 1].float() - _ft_c).abs().mean(dim=-1)
                _pf_np = np.zeros((K, _P_CP, _Ag, 6), dtype=np.float32)
                _pp_np = np.zeros((K, _P_CP, 4), dtype=np.float32)
                _ms_np = np.zeros((K, 4), dtype=np.float32)
                _cm_np = np.zeros((K, 3), dtype=np.float32)
                for _ci, _s in enumerate(cands):
                    _fi = C['fcache'].get(_s)
                    _na = min(_Ag, int(_fi['n_atoms'])) if _fi is not None else 0
                    _cal, _raw_m, _cov1, _fexp = _mk.score_spectrum_magma_v2(_m48, _i48, _prec, _pol_i, _add, _fi, ppm_sigma=7.0)
                    _ms_np[_ci] = [_cal, _raw_m, _cov1, _fexp]
                    _nf = float(len(_fi['mass'])) if _fi is not None else 0.0
                    _nr = float(_fi['n_rings']) if _fi is not None else 0.0
                    _cm_np[_ci] = [np.log1p(max(_na, 1)) / 4.5, np.log1p(_nr) / 2.5, np.log1p(_nf / max(_prec - 55.0, 100.0))]
                    if _L48 > 0 and _na > 0:
                        _pf, _pp = _mk.build_peak_atom_cleavage_features(_m48, _prec, _pol_i, _add, _fi, int(_fi['n_atoms']), ppm_sigma=7.0)
                        _pf_np[_ci, :_L48, :_na, :] = _pf[:, :_na, :]
                        _pp_np[_ci, :_L48, :] = _pp
                _ms_t = torch.from_numpy(_ms_np)
                _cm_t = torch.from_numpy(_cm_np)
                _cphys = torch.cat([_ms_t, (_fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), _cm_t], dim=-1)
                _hp_r = _hp_b[_bi:_bi + 1].float().expand(K, _P_CP, -1)
                _pv_r = _pv_b[_bi:_bi + 1].expand(K, _P_CP)
                _scc, _ = cphead(_hp_r, _pv_r, _ha_f, _av, torch.from_numpy(_pf_np), torch.from_numpy(_pp_np), _cphys, _ms_t[:, 0])
                _sccp += float(_wq4[_bi]) * _scc.float().cpu().numpy()
            cp_out = {_s: (float(_sccp[_i]) if _vg[_i] else None) for _i, _s in enumerate(cands)}
        tm['cp'] = time.time() - t

        # ---- 3D. V11, 2 ckpts weighted ----
        t = time.time()
        v11_sum, v11_wsum = {}, {}
        for net, w in nets['v11']:
            _aids, _pols, _ces, _ceks, _precs, _mzs, _its = [], [], [], [], [], [], []
            for _r in rows:
                try:
                    _prec = float(_r.precursor_mz)
                    if not np.isfinite(_prec) or _prec <= 0:
                        continue
                    _mz = _v6k.array_value(_r.ms2_mzs).astype(np.float64)
                    _it = _v6k.array_value(_r.ms2_normalized_intensities).astype(np.float64)
                    if len(_mz) != len(_it) or len(_mz) < 2:
                        continue
                    _ad = str(getattr(_r, 'adduct', '') or '')
                    _aid = _v6k.adduct_to_index(_ad)
                    _pol_i = 1 if _v6k.parse_pol(getattr(_r, 'ionization_mode', ''), _ad) >= 0.0 else -1
                    _cev, _cek = _v6k.parse_ce(getattr(_r, 'collision_energy_ev', None))
                    _aids.append(_aid)
                    _pols.append(_pol_i)
                    _ces.append(_cev)
                    _ceks.append(_cek)
                    _precs.append(_prec)
                    _mzs.append(_mz)
                    _its.append(_it)
                except Exception:
                    continue
            if not _aids:
                continue
            _sel = _v11k.select_diverse_spectra_indices(_aids, _pols, _ces, [1] * len(_aids), max_specs=4, rng=None)
            _sps = [(_mzs[i], _its[i], _precs[i], _aids[i], _pols[i], _ces[i], _ceks[i], 1.0) for i in _sel]
            _pk = _v11k.pack_multi_spectra_peaks(_sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
            _mpl = max(int(_pk['pk_valid'].sum()), 1)
            _sb = {k: torch.from_numpy(v[:_mpl]).unsqueeze(0) for k, v in _pk.items()}
            _gb = _v6k.collate_graphs(_gs, torch.device(DEV))
            _frags = []
            for _s in cands:
                _fi11 = C['fcache'].get(_s)
                if _fi11 is not None and len(_fi11['mass']) > 191:
                    if _s not in C['fcache191']:
                        C['fcache191'][_s] = _mk.enumerate_cleavage_v2(str(_s), max_frags_out=191, return_masks=True)
                    _fi11 = C['fcache191'][_s]
                _frags.append(_v11k.build_v11_frag_arrays(_fi11, max_atoms=96, max_frags=192))
            _mf = max(max(f[4] for f in _frags), 1)
            _mr = torch.zeros((K, _mf, 96), dtype=torch.float32)
            _fm = torch.zeros((K, _mf), dtype=torch.float32)
            _fc = torch.zeros((K, _mf), dtype=torch.float32)
            _fd = torch.zeros((K, _mf), dtype=torch.uint8)
            _fv = torch.zeros((K, _mf), dtype=torch.bool)
            for _ci, (_a, _b, _c, _d, _fn) in enumerate(_frags):
                if _fn > 0:
                    _mr[_ci, :_fn] = torch.from_numpy(_a)
                    _fm[_ci, :_fn] = torch.from_numpy(_b)
                    _fc[_ci, :_fn] = torch.from_numpy(_c)
                    _fd[_ci, :_fn] = torch.from_numpy(_d)
                    _fv[_ci, :_fn] = True
            _lg11, _, _ = net.forward_slates(_sb, _gb, _mr, _fm, _fc, _fd, _fv, K=K, edge_drop=0.0)
            _sc11 = _lg11[0].float().cpu().numpy()
            for _i, _s in enumerate(cands):
                if _vg[_i] and np.isfinite(float(_sc11[_i])):
                    v11_sum[_s] = v11_sum.get(_s, 0.0) + float(w) * float(_sc11[_i])
                    v11_wsum[_s] = v11_wsum.get(_s, 0.0) + float(w)
                elif _s not in v11_sum:
                    v11_sum[_s] = 0.0
                    v11_wsum[_s] = 0.0
        v11_out = {s: (v11_sum[s] / v11_wsum[s] if v11_wsum.get(s, 0.0) > 0.0 else None) for s in v11_sum}
        tm['v11'] = time.time() - t

        out = {}
        for _s, _ok in zip(cands, _vg):
            out[_s] = [v10_acc.get(_s), v9_out.get(_s), cp_out.get(_s), v11_out.get(_s)] if _ok else None
        return out, tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0, help='limit molecules (0 = all)')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(REPO, 'analysis', 'deepseek', 'r5bench', 'scores_jnliang4_bench_npc.json'))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    print('torch threads:', torch.get_num_threads(), flush=True)

    bench = B.load_bench()
    sc, gl, _ = B.load_signals()
    lists = B.baseline_lists(bench, sc, gl)
    formula, _key = B.chem()
    bench_by_mid = {m['mid']: m for m in bench}

    scores = {}
    if os.path.isfile(args.out):
        scores = json.load(open(args.out, encoding='utf-8'))
        print(f'resume: {len(scores)} molecules already scored', flush=True)

    C = dict(gcache={}, fcache={}, fcache255={}, fcache256={}, fcache191={}, elcache={}, ftcache={})
    C['dummy_g'] = _v6k.smiles_to_graph('C', max_atoms=96)

    # pre-build shared caches for all top-25 smiles (same as the notebook's cache loop)
    t_cache = time.time()
    for mid, L in lists.items():
        for _s in L['top25']:
            if _s not in C['fcache']:
                _fi = _mk.enumerate_cleavage_v2(str(_s), return_masks=True)
                C['fcache'][_s] = _fi
                _mol = _Chem.MolFromSmiles(str(_s))
                if _fi is not None and _mol is not None:
                    C['elcache'][_s] = np.array([_v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in _mol.GetAtoms()][:int(_fi['n_atoms'])], dtype=np.uint8)
                else:
                    C['elcache'][_s] = np.zeros(1, dtype=np.uint8)
            if _s not in C['gcache']:
                C['gcache'][_s] = _v6k.smiles_to_graph(str(_s), max_atoms=96)
    print(f'caches built in {time.time()-t_cache:.1f}s: {len(C["gcache"])} graphs, {len(C["fcache"])} cleavages', flush=True)

    nets = load_nets()

    mids = [m['mid'] for m in bench if args.n <= 0 or len(scores) < args.n]
    todo = [m for m in mids if m not in scores]
    print(f'{len(todo)} molecules to score', flush=True)
    t_all = time.time()
    acc = dict(v10=0.0, v9=0.0, cp=0.0, v11=0.0, n=0)
    flush_at = max(1, len(todo) // 40)
    for i, mid in enumerate(todo):
        L = lists[mid]
        cands = L['top25']
        rows = bench_rows(bench_by_mid[mid]['spectra'])
        t0 = time.time()
        try:
            out, tm = run_molecule(mid, cands, rows, nets, C, formula)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print(f'[{mid}] FAILED: {ex!r} — recording nulls', flush=True)
            out = {s: None for s in cands}
            tm = {}
        scores[mid] = out
        acc['n'] += 1
        for k in ('v10', 'v9', 'cp', 'v11'):
            acc[k] += tm.get(k, 0.0)
        if (i + 1) % flush_at == 0 or i + 1 == len(todo):
            n = max(acc['n'], 1)
            el = time.time() - t_all
            with open(args.out, 'w', encoding='utf-8') as f:
                json.dump(scores, f)
            json.dump(dict(per_mol_s={k: acc[k] / n for k in ('v10', 'v9', 'cp', 'v11')},
                           n=acc['n'], elapsed_s=el, threads=torch.get_num_threads()),
                      open(args.out.replace('.json', '_timings.json'), 'w', encoding='utf-8'))
            print(f'[{i+1}/{len(todo)}] {el:.0f}s | per-mol s: v10 {acc["v10"]/n:.2f} v9 {acc["v9"]/n:.2f} cp {acc["cp"]/n:.2f} v11 {acc["v11"]/n:.2f} | total {sum(acc[k] for k in ("v10","v9","cp","v11"))/n:.2f}', flush=True)
    print(f'DONE in {time.time()-t_all:.0f}s', flush=True)


if __name__ == '__main__':
    main()
