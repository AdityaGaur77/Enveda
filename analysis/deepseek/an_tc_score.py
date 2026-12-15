"""AN_TC DEPLOYED-CHECKPOINT copy (final ckpts as in e160 = models that SAW train molecules) of the LEAK-FREE copy (all best_validation / CV checkpoints, TimNP-CV-500 held out) of analysis/deepseek/r5_score.py.
Score same-formula candidate pools with the four e160 neural scorers (+ sanpier baseline).

Inference paths copied from analysis/outside/p531s_decoded/cell_37_dec0.py (e160):
  V10 = mean over seeds [final_v10, best_validation_v10]; per query score averaged over
        (adduct, ce-rounded, polarity, precursor-rounded) groups, then over spectra.
  V9  = final_v9, same grouped averaging.
  CP  = final_crossphys on frozen v7_g_xinst_final graph tokens; per-spectrum softmax weights.
  V11 = 0.60*best_validation_v11 + 0.40*final_v11, multi-spectrum batch.
Scores are per-candidate and independent of the other candidates, so a prefix of the
candidate list is a valid shallower pool.

Usage:
  python analysis/deepseek/r5_score.py --depth 300 --workers 2 --threads 8 --out r5_scores_300
  python analysis/deepseek/r5_score.py --depth 1000 --only work/r5_deep_keys.txt --out r5_scores_1000
"""
import argparse, hashlib, json, math, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
EXT = R / "ext"
WORK = R / "analysis/deepseek/work"
V10D = EXT / "jnliang__casmi26-scorer-v10-fwdfrag"
V11D = EXT / "jnliang__casmi26-scorer-v11-isomercross"
V9D = EXT / "jnliang__casmi26-scorer-v9-fwdfrag"
V7D = EXT / "jnliang__casmi26-scorer-v7-crossphys"
V7G = EXT / "jnliang__casmi26-scorer-v7-xinst"
SAN = EXT / "sanpier__casmi-spectrum-model-v1"
_W = {}


def _init(threads, chunk=0):
    _W["chunk"] = int(chunk or 0)
    for p in (str(V11D), str(V10D), str(V9D), str(V7D), str(V7G), str(SAN)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    import v6_phys_kit as k6
    import magma_v2_kit as mk
    import v7_xinst_kit as k7
    import v7_crossphys_kit as k7c
    import v9_fwdfrag_kit as k9
    import v10_fwdfrag_kit as k10
    import v11_isomer_crossphys_kit as k11
    _W.update(torch=torch, Chem=Chem, md=rdMolDescriptors, k6=k6, mk=mk, k7=k7, k7c=k7c,
              k9=k9, k10=k10, k11=k11)

    _W["v10"] = [V10D / "final_v10_fwdfrag.pt", V10D / "best_validation_v10_fwdfrag.pt"]
    _W["v9"] = V9D / "final_v9_fwdfrag.pt"
    _W["v11"] = [(V11D / "best_validation_v11_isomercross.pt", 0.6), (V11D / "final_v11_isomercross.pt", 0.4)]
    _W["cp"] = V7D / "final_crossphys.pt"
    _W["v7g"] = V7G / "v7_g_xinst_best/final_model.pt"

    mods = {"v10": [], "v9": None, "cp": None, "v7g": None, "v11": []}
    for p in _W["v10"]:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        n = k10.V10TimsFwdFragGPS(ck["cfg"]); n.load_state_dict(ck["state_dict"], strict=True); n.eval()
        mods["v10"].append(n)
    ck = torch.load(_W["v9"], map_location="cpu", weights_only=False)
    n = k9.V9TimsFwdFrag(ck["cfg"]); n.load_state_dict(ck["state_dict"], strict=True); n.eval()
    mods["v9"] = n
    ck = torch.load(_W["cp"], map_location="cpu", weights_only=False)
    n = k7c.V7CrossPhysHead(**ck["cfg"]); n.load_state_dict(ck["state_dict"], strict=True); n.eval()
    mods["cp"] = n
    ck = torch.load(_W["v7g"], map_location="cpu", weights_only=True)
    n = k7.V7GraphXInst(ck["cfg"]); n.load_state_dict(ck["state_dict"], strict=True); n.eval()
    mods["v7g"] = n
    for p, w in _W["v11"]:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        n = k11.V11MultiSpecIsomerCrossPhys(ck["cfg"]); n.load_state_dict(ck["state_dict"], strict=True); n.eval()
        mods["v11"].append((n, w))
    import os
    if os.environ.get("NP_FAST"):  # CP + V11 (+ sanpier) only
        mods["v10"] = []; mods["v9"] = None
    _W["mods"] = mods

    # optional sanpier baseline
    _W["san"] = None
    try:
        import features as sanf
        from model import SpectrumCandidateModel
        cfg = json.loads((SAN / "config.json").read_text())
        san = SpectrumCandidateModel(cfg)
        obj = torch.load(SAN / "best_validation_model.pt", map_location="cpu", weights_only=True)
        san.load_state_dict(obj["state_dict"]); san.eval()
        _W.update(san=san, sancfg=cfg, sanpeaks=sanf.peaks, sanmeta=sanf.metadata,
                  gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048))
    except Exception as e:
        print("sanpier unavailable:", repr(e), flush=True)


def _spec_rows(rows):
    k6 = _W["k6"]
    spec = []
    for d in rows:
        prec = float(d["precursor_mz"])
        if not np.isfinite(prec) or prec <= 0:
            continue
        mz = k6.array_value(d["mzs"]).astype(np.float64)
        it = k6.array_value(d["its"]).astype(np.float64)
        if len(mz) != len(it) or len(mz) < 2:
            continue
        ad = str(d["adduct"])
        aid = k6.adduct_to_index(ad)
        pol = k6.parse_pol(d["pol"], ad)
        pi = 1 if pol >= 0 else -1
        cev, cek = k6.parse_ce(d.get("collision_energy_ev"))
        spec.append((mz, it, prec, ad, aid, pi, float(cev), float(cek)))
    return spec


def _groups(spec):
    g = {}
    for s in spec:
        mz, it, prec, ad, aid, pi, cev, cek = s
        key = (ad, aid, round(cev / 5.0) * 5.0, int(cek > 0.5), pi, round(prec, 1))
        g.setdefault(key, []).append(s)
    return g


def _score_block(qk, keys, cs, rows):
    torch = _W["torch"]; k6 = _W["k6"]; mk = _W["mk"]; Chem = _W["Chem"]
    t0 = time.time()
    K = len(cs)
    gs, fis, els, fts = [], [], [], []
    for s in cs:
        gs.append(k6.smiles_to_graph(s, max_atoms=96))
        fi = mk.enumerate_cleavage_v2(s, return_masks=True)
        fis.append(fi)
        mol = Chem.MolFromSmiles(s)
        fts.append(_W["md"].CalcMolFormula(mol) if mol is not None else "")
        if mol is not None and fi is not None:
            els.append(np.array([k6.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi["n_atoms"])], np.uint8))
        else:
            els.append(np.zeros(1, np.uint8))
    gb = k6.collate_graphs(gs, torch.device("cpu"))
    spec = _spec_rows(rows)
    groups = _groups(spec)
    out = dict(qk=qk, n=K, tprep=round(time.time() - t0, 2), t_v10=0, t_v9=0, t_cp=0, t_v11=0, t_san=0)
    nan = np.full(K, np.nan)

    # ---------------- V10 ----------------
    t = time.time()
    v10 = np.zeros(K)
    if groups:
        per_seed = []
        for net in _W["mods"]["v10"]:
            with torch.inference_mode():
                H, av, gm, adj, ae = net.encode_graphs(gb, edge_drop=0.0)
            Ag = H.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s, fi in zip(cs, fis):
                if fi is not None and len(fi["mass"]) > 255:
                    fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
                mr, ff, fm, fn = _W["k10"].build_frag_tensors_v10(fi, max_atoms=Ag, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            mx = max(max(fn_l), 1)
            mret = torch.zeros((K, mx, Ag)); fft = torch.zeros((K, mx, 11))
            fvt = torch.zeros((K, mx), dtype=torch.bool)
            for i in range(K):
                if fn_l[i] > 0:
                    mret[i, :fn_l[i], :Ag] = torch.from_numpy(mr_l[i][:, :Ag])
                    fft[i, :fn_l[i]] = torch.from_numpy(ff_l[i]); fvt[i, :fn_l[i]] = True
            acc_g = np.zeros(K); ng = 0
            for (ad, aid, cer, cki, pi, prr), spl in groups.items():
                _, ch = _W["k10"].get_ion_channel_offsets_v10(ad, pi)
                with torch.inference_mode():
                    c10 = net.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.full((K,), float(cer)),
                                               torch.full((K,), float(cki)), torch.full((K,), float(pi)),
                                               torch.ones((K,)), torch.full((K,), float(prr)))
                    p10 = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, fft, fvt, c10,
                                                        torch.from_numpy(ch).unsqueeze(0).expand(K, -1))
                p10 = p10.float().numpy()
                fg = [_W["k10"].compute_frag_channel_gate(mr_l[i], els[i], ch)[0] if fn_l[i] > 0 else None for i in range(K)]
                sc = np.zeros(K); ns = 0
                for (mz, it, prec, _, _, _, _, _) in spl:
                    for i in range(K):
                        if fn_l[i] == 0:
                            continue
                        _, c75, _, _ = _W["k10"].score_forward_v10_multi_metric(
                            mz, it, prec, pi, ad, fm_l[i], fg[i], p10[i, :fn_l[i], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
                        sc[i] += c75
                    ns += 1
                if ns:
                    acc_g += sc / ns; ng += 1
            if ng:
                per_seed.append(acc_g / ng)
        v10 = np.mean(per_seed, axis=0) if per_seed else nan
    out["t_v10"] = round(time.time() - t, 2)

    # ---------------- V9 ----------------
    t = time.time()
    v9 = nan
    if groups and _W["mods"]["v9"] is not None:
        net = _W["mods"]["v9"]
        with torch.inference_mode():
            H, av, gm, adj = net.encode_graphs(gb, edge_drop=0.0)
        Ag = H.shape[1]
        mr_l, ff_l, fm_l, fn_l = [], [], [], []
        for s, fi in zip(cs, fis):
            if fi is not None and len(fi["mass"]) > 256:
                fi = mk.enumerate_cleavage_v2(s, max_frags_out=256, return_masks=True)
            mr, ff, fm, fn = _W["k9"].build_frag_tensors_from_finfo(fi, max_atoms=Ag, max_frags=256)
            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
        mx = max(max(fn_l), 1)
        mret = torch.zeros((K, mx, Ag)); fft = torch.zeros((K, mx, 10))
        fvt = torch.zeros((K, mx), dtype=torch.bool)
        for i in range(K):
            if fn_l[i] > 0:
                mret[i, :fn_l[i], :Ag] = torch.from_numpy(mr_l[i][:, :Ag])
                fft[i, :fn_l[i]] = torch.from_numpy(ff_l[i]); fvt[i, :fn_l[i]] = True
        v9 = np.zeros(K); ng = 0
        for (ad, aid, cer, cki, pi, prr), spl in groups.items():
            _, ch = _W["k9"].get_ion_channel_offsets(ad, pi)
            with torch.inference_mode():
                c9 = net.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.full((K,), float(cer)),
                                          torch.full((K,), float(cki)), torch.full((K,), float(pi)),
                                          torch.ones((K,)), torch.full((K,), float(prr)))
                p9 = net.predict_from_graph_tokens(H, av, gm, adj, mret, fft, fvt, c9,
                                                   torch.from_numpy(ch).unsqueeze(0).expand(K, -1)).float().numpy()
            sc = np.zeros(K); ns = 0
            for (mz, it, prec, _, _, _, _, _) in spl:
                for i in range(K):
                    if fn_l[i] == 0:
                        continue
                    c75, _, _ = _W["k9"].score_forward_merged_stein_scott(
                        mz, it, prec, pi, ad, fm_l[i], p9[i, :fn_l[i], :],
                        ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                    sc[i] += c75
                ns += 1
            if ns:
                v9 += sc / ns; ng += 1
        v9 = v9 / ng if ng else nan
    out["t_v9"] = round(time.time() - t, 2)

    # ---------------- CP ----------------
    t = time.time()
    sccp = np.zeros(K)
    P_CP = 48
    vrecs = []
    for (mz, it, prec, ad, aid, pi, cev, cek) in spec[:16]:
        if len(mz) < 3:
            continue
        meta4 = k6.build_meta_v4(prec, cev, cek, float(pi) if abs(pi) <= 1 else pi)
        m48, i48 = mz, it
        if len(m48) > P_CP:
            top = np.argsort(-i48)[:P_CP]; top.sort()
            m48, i48 = m48[top], i48[top]
        L48 = len(m48)
        pk48 = np.zeros((P_CP, 4), np.float32)
        if L48:
            pk48[:L48, 0] = m48 / 1000.0
            pk48[:L48, 1] = np.sqrt(np.clip(i48, 0, 1))
            pk48[:L48, 2] = np.log1p(100.0 * np.clip(i48, 0, 1)) / math.log1p(100.0)
            pk48[:L48, 3] = np.maximum(0.0, prec - m48) / 1000.0
        vrecs.append((pk48, L48, meta4, aid, m48, i48, prec, pi, ad))
    if vrecs:
        gnet = _W["mods"]["v7g"]; cphead = _W["mods"]["cp"]
        with torch.inference_mode():
            ha, av, _, _, _ = _W["k7c"].extract_v7g_graph_tokens(gnet, gb)
        haf = ha.float(); Ag = haf.shape[1]
        ft_c = torch.from_numpy(np.stack([k6.parse_formula_targets([f])[0][0] for f in fts]))
        x4 = torch.from_numpy(np.stack([v[0] for v in vrecs]))
        l4 = torch.tensor([v[1] for v in vrecs], dtype=torch.long)
        m4 = torch.from_numpy(np.stack([v[2] for v in vrecs]))
        a4 = torch.tensor([v[3] for v in vrecs], dtype=torch.long)
        with torch.inference_mode():
            hp_b, pv_b, _, _, _, fp_b, ql_b = _W["k7c"].extract_v7g_tokens(gnet, x4, l4, m4, a4)
        wq4 = torch.softmax(ql_b.float(), dim=0).numpy()
        for bi, (pk48, L48, meta4, aid, m48, i48, prec, pi, ad) in enumerate(vrecs):
            fl1 = (fp_b[bi:bi + 1].float() - ft_c).abs().mean(dim=-1)
            pf_np = np.zeros((K, P_CP, Ag, 6), np.float32)
            pp_np = np.zeros((K, P_CP, 4), np.float32)
            ms_np = np.zeros((K, 4), np.float32); cm_np = np.zeros((K, 3), np.float32)
            for ci in range(K):
                fi = fis[ci]
                na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pi, ad, fi, ppm_sigma=7.0)
                ms_np[ci] = [cal, raw_m, cov1, fexp]
                nf = float(len(fi["mass"])) if fi is not None else 0.0
                nr = float(fi["n_rings"]) if fi is not None else 0.0
                cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5,
                             math.log1p(nf / max(prec - 55.0, 100.0))]
                if L48 > 0 and na > 0:
                    pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pi, ad, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                    pf_np[ci, :L48, :na, :] = pf[:, :na, :]; pp_np[ci, :L48, :] = pp
            ms_t = torch.from_numpy(ms_np); cm_t = torch.from_numpy(cm_np)
            cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1).expand(K, 1), cm_t], dim=-1)
            hp_r = hp_b[bi:bi + 1].float().expand(K, P_CP, -1); pv_r = pv_b[bi:bi + 1].expand(K, P_CP)
            with torch.inference_mode():
                scc, _ = cphead(hp_r, pv_r, haf, av, torch.from_numpy(pf_np), torch.from_numpy(pp_np),
                                cphys, ms_t[:, 0])
            sccp += float(wq4[bi]) * scc.float().numpy()
    out["t_cp"] = round(time.time() - t, 2)

    # ---------------- V11 ----------------
    t = time.time()
    v11 = nan
    if spec:
        aids = [s[4] for s in spec]; pols = [s[5] for s in spec]; ces = [s[6] for s in spec]
        sele = _W["k11"].select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
        sps = [(spec[i][0], spec[i][1], spec[i][2], spec[i][4], spec[i][5], spec[i][6], spec[i][7], 1.0) for i in sele]
        pk = _W["k11"].pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
        mpl = max(int(pk["pk_valid"].sum()), 1)
        sb = {kk: torch.from_numpy(v[:mpl]).unsqueeze(0) for kk, v in pk.items()}
        frags = []
        for s, fi in zip(cs, fis):
            if fi is not None and len(fi["mass"]) > 191:
                fi = mk.enumerate_cleavage_v2(s, max_frags_out=191, return_masks=True)
            frags.append(_W["k11"].build_v11_frag_arrays(fi, max_atoms=96, max_frags=192))
        mf = max(max(f[4] for f in frags), 1)
        mr = torch.zeros((K, mf, 96)); fm = torch.zeros((K, mf)); fc = torch.zeros((K, mf))
        fd = torch.zeros((K, mf), dtype=torch.uint8); fv = torch.zeros((K, mf), dtype=torch.bool)
        for ci, (A, B, C, D, fn) in enumerate(frags):
            if fn > 0:
                mr[ci, :fn] = torch.from_numpy(A); fm[ci, :fn] = torch.from_numpy(B)
                fc[ci, :fn] = torch.from_numpy(C); fd[ci, :fn] = torch.from_numpy(D); fv[ci, :fn] = True
        acc = np.zeros(K); wsum = np.zeros(K)
        for net, w in _W["mods"]["v11"]:
            with torch.inference_mode():
                lg, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            v = lg[0].float().numpy()
            ok = np.isfinite(v)
            acc[ok] += w * v[ok]; wsum[ok] += w
        v11 = np.where(wsum > 0, acc / np.maximum(wsum, 1e-9), np.nan)
    out["t_v11"] = round(time.time() - t, 2)

    # ---------------- sanpier baseline ----------------
    t = time.time()
    san = nan
    if _W.get("san") is not None:
        try:
            sanm = _W["san"]; cfg = _W["sancfg"]
            p_recs = []
            for d in rows:
                p, nn = _W["sanpeaks"](np.asarray(d["mzs"]), np.asarray(d["its"]), float(d["precursor_mz"]), cfg["max_peaks"])
                mm, aa = _W["sanmeta"](float(d["precursor_mz"]), d.get("adduct", ""), d.get("pol", ""),
                                       d.get("collision_energy_ev"))
                p_recs.append((p, nn, mm, aa))
            if p_recs:
                with torch.inference_mode():
                    tt = [torch.as_tensor(np.array([r[j] for r in p_recs])) for j in range(4)]
                    z, p = sanm.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long())
                    zq = z.mean(0); pq = p.mean(0)
                E = np.zeros((K, cfg["fp_bits"]), np.float32)
                ok = np.zeros(K, bool)
                for i, s in enumerate(cs):
                    mol = Chem.MolFromSmiles(s)
                    if mol is None:
                        continue
                    Chem.RemoveStereochemistry(mol)
                    E[i] = _W["gen"].GetFingerprintAsNumPy(mol) + 0.0; ok[i] = True
                san = np.full(K, np.nan)
                with torch.inference_mode():
                    for st in range(0, K, 512):
                        ix = np.where(ok[st:st + 512])[0] + st
                        if not len(ix):
                            continue
                        fp = torch.as_tensor(E[ix], dtype=torch.float32)
                        v = (sanm.encode_molecules(fp) @ zq) / cfg["temperature"]
                        v = v + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
                        san[ix] = v.cpu().numpy()
        except Exception as e:
            print("sanpier failed", qk, repr(e), flush=True)
    out["t_san"] = round(time.time() - t, 2)
    out["total"] = round(time.time() - t0, 2)
    return dict(out=out, keys=keys, smiles=cs, v10=v10.tolist(), v9=v9.tolist(), cp=sccp.tolist(),
                v11=v11.tolist(), san=san.tolist())


def score_query(task):
    """Score one query's candidate prefix, in memory-bounded blocks.

    Scores are per-candidate raw values (normalised later), so blocks concatenate exactly; only
    the timings and n are summed. Keeps peak memory at block size instead of pool depth.
    """
    qk, keys, cs, rows = task
    ch = int(_W.get("chunk") or 0)
    if ch <= 0 or len(cs) <= ch:
        return _score_block(qk, keys, cs, rows)
    outs = [_score_block(qk, keys[i:i + ch], cs[i:i + ch], rows) for i in range(0, len(cs), ch)]
    m = dict(outs[0]["out"])
    m["n"] = len(cs)
    for k in ("tprep", "t_v10", "t_v9", "t_cp", "t_v11", "t_san", "total"):
        m[k] = round(sum(float(o["out"].get(k, 0) or 0) for o in outs), 2)
    m["blocks"] = len(outs)
    merged = dict(out=m, keys=list(keys), smiles=list(cs))
    for k in ("v10", "v9", "cp", "v11", "san"):
        merged[k] = list(np.concatenate([np.asarray(o[k], float) for o in outs]))
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--q", default="r5_queries.parquet")
    ap.add_argument("--cand", default="r5_pool_cands2.parquet")
    ap.add_argument("--out", default="r5_scores")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--spec", default="r5_spectra.parquet")
    a = ap.parse_args()

    q = pd.read_parquet(WORK / a.q)
    cand = pd.read_parquet(WORK / a.cand)
    sp = pd.read_parquet(WORK / a.spec)
    by_sp = {k: g.to_dict("records") for k, g in sp.groupby("key")}
    by_c = {k: g for k, g in cand.groupby("qk")}
    only = set((Path(a.only) if Path(a.only).is_absolute() else WORK / a.only).read_text().split()) if a.only else None

    tasks = []
    for r in q.itertuples(index=False):
        qk = str(r.key)
        if only is not None and qk not in only:
            continue
        g = by_c.get(qk)
        if g is None or len(g) == 0 or qk not in by_sp:
            continue
        keys = g.skey.tolist(); smiles = g.smiles.tolist()
        n = len(keys)
        # deterministic permutation; depth-d pool = prefix (nested across depths)
        seed = int.from_bytes(hashlib.md5(qk.encode()).digest()[:4], "little")
        rng = np.random.default_rng(seed)
        order = list(rng.permutation(n))
        order = order[:max(a.depth, 1)]
        tasks.append((qk, [keys[i] for i in order], [smiles[i] for i in order], by_sp[qk][:3]))
    if a.limit:
        tasks = tasks[:a.limit]
    print("score", len(tasks), "queries depth", a.depth, "workers", a.workers, "threads", a.threads, flush=True)
    t0 = time.time()
    res = []

    def _save():
        rows = []
        for r in res:
            d = dict(qk=r["out"]["qk"], keys=r["keys"], smiles=r["smiles"])
            for k in ("v10", "v9", "cp", "v11", "san"):
                d[k] = r[k]
            rows.append(d)
        pd.to_pickle(dict(rows=rows, meta=dict(depth=a.depth, wall=time.time() - t0, workers=a.workers,
                                               threads=a.threads, per_query=(time.time() - t0) / max(len(rows), 1),
                                               n_done=len(rows),
                                               timings={r["out"]["qk"]: r["out"] for r in res})),
                     WORK / (a.out + ".pkl"))

    with Pool(a.workers, initializer=_init, initargs=(a.threads, a.chunk)) as P:
        for i, r in enumerate(P.imap_unordered(score_query, tasks, chunksize=1)):
            res.append(r)
            if (i + 1) % 5 == 0:
                _save()
                print("  %d/%d done  %.0f s  %.1f s/query" % (i + 1, len(tasks), time.time() - t0,
                                                             (time.time() - t0) / (i + 1)), flush=True)
    dt = time.time() - t0
    print("done %.1f s = %.2f h ; per query %.1f s" % (dt, dt / 3600, dt / max(len(res), 1)), flush=True)
    _save()
    print("saved", WORK / (a.out + ".pkl"), flush=True)
    tt = pd.DataFrame([r["out"] for r in res])
    print(tt[["n", "tprep", "t_v10", "t_v9", "t_cp", "t_v11", "t_san", "total"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
