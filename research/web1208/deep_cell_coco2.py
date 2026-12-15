# ===== ours (p531co2): COCONUT same-formula rescoring (0.25 CP + V10) in the WEAK group only, outsiders at ranks 2-11 =====
# web1208 T3/T6: 209 leak-free NP molecules, all COCONUT same-formula structures (median 34): CP+V11 top25 .947, top1 .32
# (random .62/.05). Weak group = truth at rank 1 or absent (ranks 2-25 hold ~0.001), so a fill there costs ~nothing.
# R5_DEEP / r8: on held-out molecules the jnliang CrossPhys (+V11) scorers rank the truth top-25 in ~87-94% of a
# 300-deep same-formula PubChem pool (sanpier 26%, random 8%). Our 25 miss the truth for ~39% of hidden molecules.
# This cell: for each list without a library match, take the leader's formula, pull same-formula PubChem-tier
# structures (+-10 ppm), score them together with our own 25 by CP+V11 (z-sum), and insert the best outsiders
# that beat every non-leader member of our list. Rank 1 is never changed. Any error / time guard -> list unchanged.
import hashlib as _dph, json as _dpj, os as _dpo, sys as _dps, time as _dpt, traceback as _dptb
from pathlib import Path as _DPP
import numpy as _dpn, pandas as _dpd

DP_ON = True
DP_SRC = 'coco'         # 'pubchem' = PubChem tier (pc_*.npy); 'vt' = 47.7M virtual NP tier (ishankarnick/casmi26-vt0, vt_*.npy)
DP_WIN_CAP = 40000        # same-mass window rows parsed per molecule (md5 subset beyond)
DP_SAN_K = 500            # sanpier (fingerprint, cheap) keeps this many of the same-formula pool for CP
DP_POOL_CAP = 500         # same-formula outsiders CP-scored per molecule (md5 subset when the pool is larger)
DP_DEPTH = 100            # CP top outsiders that V11 also scores (r9_prefilter r8_full: CP top100 .854, top150 .875, all .896)
DP_SLOTS = tuple(range(2, 12))     # output ranks given to accepted outsiders, best first (R8_SLOTS rank2+4+6: +.067)
DP_BEAT_ALL = False       # True: an outsider is accepted only if it beats every list member at ranks 2-25
DP_LIB_GUARD = 0.825      # skip lists with a library match >= this
DP_MAX_SPEC = 4
DP_W = dict(cp=0.25, v11=0.0, v10=1.0)   # T6 (209 NP pools, slots 2-11): CP+V11 .288, V10 .333, .25CP+V10 .339
DP_WEAK_ONLY = True       # rerun: only lists in the notebook's _weak_group() (cell 38)
DP_WORKERS = 4
DP_START_MAX_H = 8.3      # session hours: later -> no deep stage (cell 41 itself runs up to 8.8/8.9)
DP_ABORT_H = 8.75         # session hours: stop scoring, apply what is done
DP_PPM = 5.0              # same formula = same exact mass: a tight window only saves RDKit parsing
DP_GPU = True             # workers put the nets on cuda:(pid % n_gpu) when CUDA is present


def _dp_find(roots, name):
    """First file whose path ends with name (name may hold a folder: 'v7_g_xinst_final/final_model.pt')."""
    parts = name.split('/')
    for r in roots:
        r = _DPP(r)
        if r.is_dir():
            hit = sorted((q for q in r.rglob(parts[-1]) if q.as_posix().endswith(name)), key=lambda q: len(str(q)))
            if hit:
                return hit[0]
    return None


def _dp_san_path(roots):
    """sanpier casmi-spectrum-model-v1: the features.py next to model.py, config.json, best_validation_model.pt."""
    for r in roots:
        r = _DPP(r)
        if r.is_dir():
            for q in sorted(r.rglob('features.py'), key=lambda q: len(str(q))):
                if all((q.parent / n).is_file() for n in ('model.py', 'config.json', 'best_validation_model.pt')):
                    return q
    return None


def _dp_paths(roots):
    f = lambda n: _dp_find(roots, n)
    p = dict(cp=f('final_crossphys.pt'), v7g=f('v7_g_xinst_final/final_model.pt'),
             v11bv=f('best_validation_v11_isomercross.pt'), v11fn=f('final_v11_isomercross.pt'),
             v10bv=f('best_validation_v10_fwdfrag.pt'), v10fn=f('final_v10_fwdfrag.pt'),
             san=_dp_san_path(roots),
             pcm=f('pc_mass.npy'), pco=f('pc_off.npy'), pcs=f('pc_smiles.npy'), pck=f('pc_ik14.npy'))
    if DP_SRC == 'coco':   # v2 pool (in the V4G assets): src 2 = COCONUT, 3 = COCONUT-2026 add-on
        pm = f('casmi26-v2-pool/pool_meta.parquet') or next((q for q in sorted(_DPP('/kaggle/input').rglob('pool_meta.parquet'))
                                                             if q.parent.name.endswith('casmi26-v2-pool')), None)
        p.update(pcm=pm, pco=None, pcs=None, pck=None, san=None)
        miss = [k for k, v in p.items() if v is None and k not in ('v11fn', 'v10fn', 'pco', 'pcs', 'pck', 'san')]
        if miss:
            raise RuntimeError(f'deep stage inputs missing: {miss}')
        return p
    if DP_SRC == 'vt':
        p.update(pcm=f('vt_mass.npy'), pco=f('vt_off.npy'), pcs=f('vt_smiles.npy'), pck=None)
    miss = [k for k, v in p.items() if v is None and k != 'v11fn' and not (k == 'pck' and DP_SRC == 'vt')]
    if miss:
        raise RuntimeError(f'deep stage inputs missing: {miss}')
    return p


_DPW = {}


def _dp_init(paths, threads):
    """Worker init: CP (V7-G XInst tokens + CrossPhys head) and V11 (best_validation 0.6 + final 0.4)."""
    import torch
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    # kit search order as analysis/deepseek/r5_score.py: V7-G XInst dir, then CrossPhys dir, then V11 dir
    for d in (_DPP(paths['v10bv']).parent, _DPP(paths['v11bv']).parent, _DPP(paths['cp']).parent, _DPP(paths['v7g']).parent.parent):
        d = str(d)
        if d in _dps.path:
            _dps.path.remove(d)
        _dps.path.insert(0, d)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    import v6_phys_kit as k6, magma_v2_kit as mk, v7_xinst_kit as k7, v7_crossphys_kit as k7c
    import v11_isomer_crossphys_kit as k11
    import v10_fwdfrag_kit as k10
    v10 = []
    for p in (paths['v10bv'], paths.get('v10fn')):   # e160 V10 = mean over the two seeds
        if p:
            ck = torch.load(p, map_location='cpu', weights_only=False)
            n = k10.V10TimsFwdFragGPS(ck['cfg']); n.load_state_dict(ck['state_dict'], strict=True); n.eval()
            v10.append(n)
    _DPW.update(k10=k10, v10=v10)
    _DPW.update(torch=torch, Chem=Chem, md=rdMolDescriptors, k6=k6, mk=mk, k7=k7, k7c=k7c, k11=k11)
    ck = torch.load(paths['cp'], map_location='cpu', weights_only=False)
    cp = k7c.V7CrossPhysHead(**ck['cfg']); cp.load_state_dict(ck['state_dict'], strict=True); cp.eval()
    ck = torch.load(paths['v7g'], map_location='cpu', weights_only=True)
    g = k7.V7GraphXInst(ck['cfg']); g.load_state_dict(ck['state_dict'], strict=True); g.eval()
    v11 = []
    for p, w in ((paths['v11bv'], 0.6), (paths.get('v11fn'), 0.4)):
        if p:
            ck = torch.load(p, map_location='cpu', weights_only=False)
            n = k11.V11MultiSpecIsomerCrossPhys(ck['cfg']); n.load_state_dict(ck['state_dict'], strict=True); n.eval()
            v11.append((n, w))
    dev = torch.device('cpu')
    if DP_GPU and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        dev = torch.device(f'cuda:{_dpo.getpid() % torch.cuda.device_count()}')
    cp.to(dev); g.to(dev)
    for n in _DPW['v10']:
        n.to(dev)
    for n, _ in v11:
        n.to(dev)
    _DPW.update(cp=cp, v7g=g, v11=v11, dev=dev)
    if paths.get('san'):   # sanpier spectrum->fingerprint model: stage-0 filter of big same-formula pools
        sd = _DPP(paths['san']).parent
        _dps.path.insert(0, str(sd))
        import features as sanf
        from model import SpectrumCandidateModel
        from rdkit.Chem import rdFingerprintGenerator
        cfg = _dpj.loads((sd / 'config.json').read_text())
        sm = SpectrumCandidateModel(cfg)
        sm.load_state_dict(torch.load(sd / 'best_validation_model.pt', map_location='cpu', weights_only=True)['state_dict'])
        sm.eval().to(dev)
        _DPW.update(san=sm, sancfg=cfg, sanf=sanf, gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048))


def _dp_spec(rows):
    k6 = _DPW['k6']
    spec = []
    for d in rows:
        try:
            prec = float(d['precursor_mz'])
            mz = k6.array_value(d['mzs']).astype(_dpn.float64)
            it = k6.array_value(d['its']).astype(_dpn.float64)
        except Exception:
            continue
        if not _dpn.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2:
            continue
        ad = str(d['adduct'])
        pol = k6.parse_pol(d['pol'], ad)
        cev, cek = k6.parse_ce(d.get('collision_energy_ev'))
        spec.append((mz, it, prec, ad, k6.adduct_to_index(ad), 1 if pol >= 0 else -1, float(cev), float(cek)))
    return spec


def _dp_score(task, arms=('cp', 'v11')):
    """task = (mid, smiles list, spectrum rows) -> dict(mid, cp, v11) (lists aligned with smiles; NaN = unscored)."""
    import math
    mid, cs, rows = task
    torch, k6, mk, Chem = _DPW['torch'], _DPW['k6'], _DPW['mk'], _DPW['Chem']
    K = len(cs)
    nan = [float('nan')] * K
    try:
        gs, fis, fts = [], [], []
        for s in cs:
            gs.append(k6.smiles_to_graph(s, max_atoms=96))
            fis.append(mk.enumerate_cleavage_v2(s, return_masks=True))
            mol = Chem.MolFromSmiles(s)
            fts.append(_DPW['md'].CalcMolFormula(mol) if mol is not None else '')
        dev = _DPW['dev']
        gb = k6.collate_graphs(gs, dev)
        spec = _dp_spec(rows)
        if not spec:
            return dict(mid=mid, cp=nan, v11=nan, err='no spectra')
        # ---- CP (as e160 / r5_score.py) ----
        sccp = _dpn.zeros(K)
        P_CP = 48
        vrecs = []
        for (mz, it, prec, ad, aid, pi, cev, cek) in spec[:16]:
            if len(mz) < 3:
                continue
            meta4 = k6.build_meta_v4(prec, cev, cek, float(pi) if abs(pi) <= 1 else pi)
            m48, i48 = mz, it
            if len(m48) > P_CP:
                top = _dpn.argsort(-i48)[:P_CP]; top.sort()
                m48, i48 = m48[top], i48[top]
            L48 = len(m48)
            pk48 = _dpn.zeros((P_CP, 4), _dpn.float32)
            if L48:
                pk48[:L48, 0] = m48 / 1000.0
                pk48[:L48, 1] = _dpn.sqrt(_dpn.clip(i48, 0, 1))
                pk48[:L48, 2] = _dpn.log1p(100.0 * _dpn.clip(i48, 0, 1)) / math.log1p(100.0)
                pk48[:L48, 3] = _dpn.maximum(0.0, prec - m48) / 1000.0
            vrecs.append((pk48, L48, meta4, aid, m48, i48, prec, pi, ad))
        cpv = nan
        if vrecs and 'cp' in arms:
            gnet, cphead = _DPW['v7g'], _DPW['cp']
            with torch.inference_mode():
                ha, av, _, _, _ = _DPW['k7c'].extract_v7g_graph_tokens(gnet, gb)
            haf = ha.float(); Ag = haf.shape[1]
            ft_c = torch.from_numpy(_dpn.stack([k6.parse_formula_targets([f])[0][0] for f in fts])).to(dev)
            x4 = torch.from_numpy(_dpn.stack([v[0] for v in vrecs])).to(dev)
            l4 = torch.tensor([v[1] for v in vrecs], dtype=torch.long, device=dev)
            m4 = torch.from_numpy(_dpn.stack([v[2] for v in vrecs])).to(dev)
            a4 = torch.tensor([v[3] for v in vrecs], dtype=torch.long, device=dev)
            with torch.inference_mode():
                hp_b, pv_b, _, _, _, fp_b, ql_b = _DPW['k7c'].extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq4 = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            for bi, (pk48, L48, meta4, aid, m48, i48, prec, pi, ad) in enumerate(vrecs):
                fl1 = (fp_b[bi:bi + 1].float() - ft_c).abs().mean(dim=-1)
                pf_np = _dpn.zeros((K, P_CP, Ag, 6), _dpn.float32)
                pp_np = _dpn.zeros((K, P_CP, 4), _dpn.float32)
                ms_np = _dpn.zeros((K, 4), _dpn.float32); cm_np = _dpn.zeros((K, 3), _dpn.float32)
                for ci in range(K):
                    fi = fis[ci]
                    na = min(Ag, int(fi['n_atoms'])) if fi is not None else 0
                    cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pi, ad, fi, ppm_sigma=7.0)
                    ms_np[ci] = [cal, raw_m, cov1, fexp]
                    nf = float(len(fi['mass'])) if fi is not None else 0.0
                    nr = float(fi['n_rings']) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5,
                                 math.log1p(nf / max(prec - 55.0, 100.0))]
                    if L48 > 0 and na > 0:
                        pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pi, ad, fi, int(fi['n_atoms']), ppm_sigma=7.0)
                        pf_np[ci, :L48, :na, :] = pf[:, :na, :]; pp_np[ci, :L48, :] = pp
                ms_t = torch.from_numpy(ms_np).to(dev); cm_t = torch.from_numpy(cm_np).to(dev)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1).expand(K, 1), cm_t], dim=-1)
                hp_r = hp_b[bi:bi + 1].float().expand(K, P_CP, -1); pv_r = pv_b[bi:bi + 1].expand(K, P_CP)
                with torch.inference_mode():
                    scc, _ = cphead(hp_r, pv_r, haf, av, torch.from_numpy(pf_np).to(dev), torch.from_numpy(pp_np).to(dev),
                                    cphys, ms_t[:, 0])
                sccp += float(wq4[bi]) * scc.float().cpu().numpy()
            cpv = sccp.tolist()
        # ---- V11 ----
        if 'v11' not in arms:
            return dict(mid=mid, cp=cpv, v11=nan)
        k11 = _DPW['k11']
        aids = [s[4] for s in spec]; pols = [s[5] for s in spec]; ces = [s[6] for s in spec]
        sele = k11.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
        sps = [(spec[i][0], spec[i][1], spec[i][2], spec[i][4], spec[i][5], spec[i][6], spec[i][7], 1.0) for i in sele]
        pk = k11.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
        mpl = max(int(pk['pk_valid'].sum()), 1)
        sb = {kk: torch.from_numpy(v[:mpl]).unsqueeze(0).to(dev) for kk, v in pk.items()}
        frags = []
        for s, fi in zip(cs, fis):
            if fi is not None and len(fi['mass']) > 191:
                fi = mk.enumerate_cleavage_v2(s, max_frags_out=191, return_masks=True)
            frags.append(k11.build_v11_frag_arrays(fi, max_atoms=96, max_frags=192))
        mf = max(max(f[4] for f in frags), 1)
        mr = torch.zeros((K, mf, 96)); fm = torch.zeros((K, mf)); fc = torch.zeros((K, mf))
        fd = torch.zeros((K, mf), dtype=torch.uint8); fv = torch.zeros((K, mf), dtype=torch.bool)
        for ci, (A, B, C, D, fn) in enumerate(frags):
            if fn > 0:
                mr[ci, :fn] = torch.from_numpy(A); fm[ci, :fn] = torch.from_numpy(B)
                fc[ci, :fn] = torch.from_numpy(C); fd[ci, :fn] = torch.from_numpy(D); fv[ci, :fn] = True
        mr, fm, fc, fd, fv = (x.to(dev) for x in (mr, fm, fc, fd, fv))
        acc = _dpn.zeros(K); wsum = _dpn.zeros(K)
        for net, w in _DPW['v11']:
            with torch.inference_mode():
                lg, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            v = lg[0].float().cpu().numpy(); ok = _dpn.isfinite(v)
            acc[ok] += w * v[ok]; wsum[ok] += w
        v11 = _dpn.where(wsum > 0, acc / _dpn.maximum(wsum, 1e-9), _dpn.nan).tolist()
        return dict(mid=mid, cp=cpv, v11=v11)
    except Exception as ex:
        return dict(mid=mid, cp=nan, v11=nan, err=repr(ex)[:300])


def _dp_v10(cs, rows):
    """V10 forward-fragment score per candidate (as research/web1208/np_score.py), NaN list on failure."""
    torch, k6, mk, k10, Chem, dev = _DPW['torch'], _DPW['k6'], _DPW['mk'], _DPW['k10'], _DPW['Chem'], _DPW['dev']
    K = len(cs)
    try:
        gs, fis, els = [], [], []
        for s in cs:
            gs.append(k6.smiles_to_graph(s, max_atoms=96))
            fi = mk.enumerate_cleavage_v2(s, return_masks=True); fis.append(fi)
            mol = Chem.MolFromSmiles(s)
            els.append(_dpn.array([k6.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi['n_atoms'])], _dpn.uint8)
                       if mol is not None and fi is not None else _dpn.zeros(1, _dpn.uint8))
        gb = k6.collate_graphs(gs, dev)
        groups = {}
        for sp in _dp_spec(rows):
            mz, it, prec, ad, aid, pi, cev, cek = sp
            groups.setdefault((ad, aid, round(cev / 5.0) * 5.0, int(cek > 0.5), pi, round(prec, 1)), []).append(sp)
        if not groups:
            return [float('nan')] * K
        per_seed = []
        for net in _DPW['v10']:
            with torch.inference_mode():
                H, av, gm, adj, ae = net.encode_graphs(gb, edge_drop=0.0)
            Ag = H.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s, fi in zip(cs, fis):
                if fi is not None and len(fi['mass']) > 255:
                    fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
                mr, ff, fm, fn = k10.build_frag_tensors_v10(fi, max_atoms=Ag, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            mx = max(max(fn_l), 1)
            mret = torch.zeros((K, mx, Ag)); fft = torch.zeros((K, mx, 11)); fvt = torch.zeros((K, mx), dtype=torch.bool)
            for i in range(K):
                if fn_l[i] > 0:
                    mret[i, :fn_l[i], :Ag] = torch.from_numpy(mr_l[i][:, :Ag])
                    fft[i, :fn_l[i]] = torch.from_numpy(ff_l[i]); fvt[i, :fn_l[i]] = True
            mret, fft, fvt = mret.to(dev), fft.to(dev), fvt.to(dev)
            acc, ng = _dpn.zeros(K), 0
            for (ad, aid, cer, cki, pi, prr), spl in groups.items():
                _, ch = k10.get_ion_channel_offsets_v10(ad, pi)
                with torch.inference_mode():
                    full = lambda v, dt=torch.float32: torch.full((K,), v, dtype=dt, device=dev)
                    c10 = net.encode_condition(full(aid, torch.long), full(float(cer)), full(float(cki)), full(float(pi)),
                                               full(1.0), full(float(prr)))
                    p10 = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, fft, fvt, c10,
                                                        torch.from_numpy(ch).to(dev).unsqueeze(0).expand(K, -1))
                p10 = p10.float().cpu().numpy()
                fg = [k10.compute_frag_channel_gate(mr_l[i], els[i], ch)[0] if fn_l[i] > 0 else None for i in range(K)]
                sc, ns = _dpn.zeros(K), 0
                for (mz, it, prec, _, _, _, _, _) in spl:
                    for i in range(K):
                        if fn_l[i]:
                            sc[i] += k10.score_forward_v10_multi_metric(mz, it, prec, pi, ad, fm_l[i], fg[i], p10[i, :fn_l[i], :],
                                                                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)[1]
                    ns += 1
                if ns:
                    acc += sc / ns; ng += 1
            if ng:
                per_seed.append(acc / ng)
        return (_dpn.mean(per_seed, axis=0) if per_seed else _dpn.full(K, _dpn.nan)).tolist()
    except Exception:
        return [float('nan')] * K


def _dp_pool_init(paths, threads):
    _dp_init(paths, threads)
    if DP_SRC == 'coco':
        pm = _dpd.read_parquet(paths['pcm'], columns=['key', 'smiles', 'formula', 'src'])
        pm = pm[pm.src >= 2].drop_duplicates('key')
        _DPW['coco'] = {f: list(zip(g.key, g.smiles)) for f, g in pm.groupby('formula')}
        _DPW['pck'] = 'coco'
        return
    _DPW['pcm'] = _dpn.load(paths['pcm'], mmap_mode='r')
    _DPW['pco'] = _dpn.load(paths['pco'], mmap_mode='r')
    _DPW['pcs'] = _dpn.load(paths['pcs'], mmap_mode='r')
    _DPW['pck'] = _dpn.load(paths['pck'], mmap_mode='r') if paths.get('pck') else None


def _dp_window(target, ppm):
    mass, off, buf, ik = _DPW['pcm'], _DPW['pco'], _DPW['pcs'], _DPW['pck']
    tol = target * ppm * 1e-6
    lo = int(_dpn.searchsorted(mass, target - tol, 'left'))
    hi = int(_dpn.searchsorted(mass, target + tol, 'right'))
    if hi <= lo:
        return []
    o = _dpn.asarray(off[lo:hi + 1], _dpn.int64)
    raw = bytes(buf[o[0]:o[-1]]); b = o[0]
    sm = [raw[o[i] - b:o[i + 1] - b].decode('ascii', 'ignore') for i in range(hi - lo)]
    if ik is None:   # vt tier: no key file; the SMILES stands in until the mol is parsed
        return [(s, s) for s in sm]
    return [(ik[lo + i].decode('ascii', 'ignore') if isinstance(ik[lo + i], bytes) else str(ik[lo + i]), sm[i])
            for i in range(hi - lo)]


def _dp_san(mols, rows):
    """sanpier score per mol (higher = better) or None; as analysis/deepseek/r5_score.py's baseline arm."""
    torch, cfg, sanf, sm, dev = _DPW['torch'], _DPW['sancfg'], _DPW['sanf'], _DPW['san'], _DPW['dev']
    try:
        recs = []
        for d in rows:
            p, nn = sanf.peaks(_dpn.asarray(_DPW['k6'].array_value(d['mzs'])), _dpn.asarray(_DPW['k6'].array_value(d['its'])),
                               float(d['precursor_mz']), cfg['max_peaks'])
            mm, aa = sanf.metadata(float(d['precursor_mz']), d.get('adduct', ''), d.get('pol', ''), d.get('collision_energy_ev'))
            recs.append((p, nn, mm, aa))
        if not recs:
            return None
        with torch.inference_mode():
            tt = [torch.as_tensor(_dpn.array([r[j] for r in recs])).to(dev) for j in range(4)]
            z, p = sm.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long())
            zq, pq = z.mean(0), p.mean(0)
            out = _dpn.full(len(mols), -_dpn.inf)
            Chem = _DPW['Chem']
            for st in range(0, len(mols), 1024):
                E = _dpn.zeros((min(1024, len(mols) - st), cfg['fp_bits']), _dpn.float32)
                for i, m in enumerate(mols[st:st + 1024]):
                    m = Chem.Mol(m); Chem.RemoveStereochemistry(m)
                    E[i] = _DPW['gen'].GetFingerprintAsNumPy(m)
                fp = torch.as_tensor(E).to(dev)
                v = (sm.encode_molecules(fp) @ zq) / cfg['temperature'] + cfg['fp_score_weight'] * (fp @ pq) / cfg['fp_bits']
                out[st:st + len(E)] = v.float().cpu().numpy()
        return out
    except Exception:
        return None


def _dp_job(task):
    """task = (mid, list smiles, rows, depth, ppm) -> scores of list + same-formula PubChem outsiders."""
    mid, L, rows, depth, ppm = task
    Chem, md = _DPW['Chem'], _DPW['md']
    t0 = _dpt.time()
    try:
        lead = Chem.MolFromSmiles(L[0])
        if lead is None:
            return dict(mid=mid, err='leader unparsable')
        fl = md.CalcMolFormula(lead)
        exact = md.CalcExactMolWt(lead)
        own = set()
        for s in L:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                own.add(Chem.MolToInchiKey(m)[:14])
        win = _DPW['coco'].get(fl, []) if DP_SRC == 'coco' else _dp_window(exact, ppm)
        if len(win) > DP_WIN_CAP:   # deterministic subset, independent of list order
            win = sorted(win, key=lambda kv: _dph.md5((mid + kv[0]).encode()).hexdigest())[:DP_WIN_CAP]
        seen, outs, mols = set(own), [], []
        for k, s in win:
            if k in seen:
                continue
            m = Chem.MolFromSmiles(s)
            if m is None or md.CalcMolFormula(m) != fl:
                continue
            if _DPW.get('pck') is None:
                k = Chem.MolToInchiKey(m)[:14]
                if k in seen:
                    continue
            seen.add(k); outs.append((k, s)); mols.append(m)
        n_pool = len(outs)
        sv = None
        if n_pool > DP_SAN_K and _DPW.get('san') is not None:
            sv = _dp_san(mols, rows)
            if sv is not None:
                keep = _dpn.argsort(-sv, kind='stable')[:DP_SAN_K]
                outs = [outs[i] for i in sorted(keep)]
        del mols
        if n_pool > DP_POOL_CAP:   # deterministic subset, independent of list order
            outs.sort(key=lambda kv: _dph.md5((mid + kv[0]).encode()).hexdigest())
            outs = outs[:DP_POOL_CAP]
        nL = len(L)
        cpl, cpo = None, []
        for c0 in range(0, max(len(outs), 1), 300):   # CP is per-candidate: chunks only bound memory
            a = _dp_score((mid, (list(L) if cpl is None else []) + [s for _, s in outs[c0:c0 + 300]], rows), arms=('cp',))
            if 'err' in a:
                return dict(mid=mid, err='cp: ' + a['err'])
            if cpl is None:
                cpl, a['cp'] = a['cp'][:nL], a['cp'][nL:]
            cpo += list(a['cp'])
        cpo = _dpn.asarray(cpo, float)
        keep = _dpn.argsort(-_dpn.where(_dpn.isfinite(cpo), cpo, -_dpn.inf), kind='stable')[:depth]
        outs = [outs[i] for i in keep]
        r = _dp_score((mid, list(L) + [s for _, s in outs], rows), arms=('v11',))   # CP already known
        r['cp'] = list(cpl) + [float(cpo[i]) for i in keep]
        r['v10'] = _dp_v10(list(L) + [s for _, s in outs], rows)
        r.update(n_list=nL, n_pool=n_pool, san_used=sv is not None, dev=str(_DPW.get('dev')), out_smiles=[s for _, s in outs], formula=fl, secs=round(_dpt.time() - t0, 2))
        return r
    except Exception as ex:
        return dict(mid=mid, err=repr(ex)[:300])


def _dp_z(v):
    v = _dpn.asarray(v, float); ok = _dpn.isfinite(v); out = _dpn.zeros_like(v)
    if ok.sum() > 1 and v[ok].std() > 1e-12:
        out[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return out


def _dp_decide(r, key, slots=DP_SLOTS, beat_all=DP_BEAT_ALL):
    """Returns the new list (or None) for one scored molecule."""
    nL = r['n_list']
    s = DP_W['cp'] * _dp_z(r['cp']) + DP_W['v11'] * _dp_z(r['v11']) + DP_W['v10'] * _dp_z(r['v10'])
    L = r['_L']
    own_keys = {key(x) for x in L}
    bar = max(s[1:nL]) if (beat_all and nL > 1) else -_dpn.inf
    order = sorted(range(nL, len(s)), key=lambda i: -s[i])
    acc = []
    for i in order:
        if s[i] <= bar or len(acc) >= len(slots):
            break
        smi = r['out_smiles'][i - nL]
        k = key(smi)
        if k is None or k in own_keys:
            continue
        own_keys.add(k); acc.append((smi, float(s[i] - bar)))
    if not acc:
        return None, []
    new = list(L)
    for (smi, _), slot in zip(acc, slots):
        new.insert(slot - 1, smi)
    return new[:25], acc


def _dp_run(work, comp, g, roots):
    rerun = bool(g.get('IS_RERUN'))
    el = (_dpt.time() - float(g['NB_T0'])) / 3600
    audit = dict(rerun=rerun, session_h=round(el, 3), depth=DP_DEPTH, pool_cap=DP_POOL_CAP, slots=list(DP_SLOTS), beat_all=DP_BEAT_ALL)
    work, comp = _DPP(work), _DPP(comp)
    sub = _dpd.read_csv(work / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: [t for t in x.split(';') if t] for m, x in zip(sub.molecule_id, sub.smiles)}
    reason, changes = None, {}
    try:
        if not DP_ON:
            raise RuntimeError('DP_ON False')
        if rerun and el > DP_START_MAX_H:
            raise RuntimeError(f'session {el:.2f} h > {DP_START_MAX_H}')
        deadline = float(g['NB_T0']) + DP_ABORT_H * 3600 if rerun else _dpt.time() + 1800
        paths = {k: str(v) for k, v in _dp_paths(roots).items() if v is not None}
        _, key = g['_c2_chem']()
        lib = g['_c2_libmax'](str(work), g)
        t = _dpd.read_parquet(comp / 'test.parquet', columns=['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities',
                              'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev'])
        rows = {}
        for r in t.itertuples(index=False):
            rows.setdefault(str(r.molecule_id), []).append(dict(precursor_mz=r.precursor_mz, mzs=r.ms2_mzs,
                            its=r.ms2_normalized_intensities, adduct=r.adduct, pol=r.ionization_mode,
                            collision_energy_ev=r.collision_energy_ev))
        if rerun:
            mids = list(lists)
        else:
            fz = work / 'frozen_candidate_evidence.parquet'
            ev = _dpd.read_parquet(fz) if fz.exists() else None
            mids = sorted(set(ev.loc[ev.processed == True, 'molecule_id'].astype(str))) if ev is not None else list(lists)[:12]
            if ev is not None:   # commit = dry run: real candidates (commit lists are placeholders), no lib guard
                ev = ev.sort_values(['molecule_id', 'baseline_rank'])
                lists = {**lists, **{str(m): list(gr.smiles) for m, gr in ev.groupby('molecule_id')}}
                lib = {}
        weak = g['_weak_group'](str(work)) if (rerun and DP_WEAK_ONLY) else None
        audit['n_weak'] = None if weak is None else len(weak)
        tasks = [(m, lists[m][:25], rows.get(m, [])[:DP_MAX_SPEC], DP_DEPTH, DP_PPM) for m in mids
                 if len(lists.get(m, [])) >= 1 and rows.get(m) and lib.get(m, 0.0) < DP_LIB_GUARD
                 and (weak is None or str(m) in weak)]
        tasks.sort(key=lambda t: (lib.get(t[0], 0.0), t[0]))   # weakest library match first: a cut run keeps the likeliest misses
        audit.update(n_tasks=len(tasks), n_lib_skipped=sum(lib.get(m, 0.0) >= DP_LIB_GUARD for m in mids))
        import multiprocessing as _dpmp
        ctx = _dpmp.get_context('spawn')   # CUDA-safe; needs this code imported as a module (the cell writes dp_mod.py)
        res, errs = [], 0
        with ctx.Pool(DP_WORKERS, initializer=_dp_pool_init, initargs=(paths, 1)) as P:
            for r in P.imap_unordered(_dp_job, tasks, chunksize=1):
                res.append(r); errs += 'err' in r
                if _dpt.time() > deadline:
                    audit['deadline_hit_after'] = len(res)
                    P.terminate(); break
        audit.update(n_scored=len(res), n_err=errs, errors=[r['err'] for r in res if 'err' in r][:5],
                     pool_median=float(_dpn.median([r['n_pool'] for r in res if 'n_pool' in r] or [0])),
                     n_san=sum(bool(r.get('san_used')) for r in res), dev=sorted({r.get('dev', '?') for r in res}),
                     secs_median=float(_dpn.median([r['secs'] for r in res if 'secs' in r] or [0])))
        fired = []
        for r in res:
            if 'err' in r:
                continue
            r['_L'] = lists[r['mid']][:25]
            new, acc = _dp_decide(r, key)
            if new is not None:
                assert new[0] == r['_L'][0] and len(new) <= 25
                changes[r['mid']] = new
                fired.append(dict(mid=r['mid'], n_pool=r['n_pool'], ins=[a[0] for a in acc], margin=[round(a[1], 3) for a in acc]))
        audit.update(n_fired=len(fired), fired=fired[:60],
                     n_v10_ok=sum(bool(_dpn.isfinite(r.get('v10', [_dpn.nan])).any()) for r in res if 'err' not in r))
    except Exception:
        reason = _dptb.format_exc()[-1500:]
        changes = {}
    audit['reason'] = reason
    (work / 'dp_audit.json').write_text(_dpj.dumps(audit, indent=1, default=str))
    if changes and rerun:
        out = sub.assign(smiles=[';'.join(changes.get(m, lists[m])) if m in changes else x
                                 for m, x in zip(sub.molecule_id, sub.smiles)])
        assert list(out.molecule_id) == list(sub.molecule_id)
        (work / 'submission_before_dp.csv').write_text((work / 'submission.csv').read_text())
        out.to_csv(work / 'submission.csv', index=False)
    print(f"[dp] rerun={rerun} tasks={audit.get('n_tasks')} scored={audit.get('n_scored')} fired={audit.get('n_fired')} "
          f"pool_median={audit.get('pool_median')} reason={(reason or 'ok')[-300:]}", flush=True)
    return audit
