"""Time the four e160 neural scorers on K candidates of one query (CPU).

Usage: python analysis/deepseek/r5_bench_scorers.py [K] [threads]
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R = Path(r"C:/Users/adity/Downloads/Enveda")
EXT = R / "ext"
WORK = R / "analysis/deepseek/work"
V10D = EXT / "jnliang__casmi26-scorer-v10-fwdfrag"
V11D = EXT / "jnliang__casmi26-scorer-v11-isomercross"
V9D = EXT / "jnliang__casmi26-scorer-v9-fwdfrag"
V7D = EXT / "jnliang__casmi26-scorer-v7-crossphys"
V7G = EXT / "jnliang__casmi26-scorer-v7-xinst"

for p in (str(V11D), str(V10D), str(V9D), str(V7D), str(V7G)):
    if p not in sys.path:
        sys.path.insert(0, p)

import v6_phys_kit as k6
import magma_v2_kit as mk
import v7_xinst_kit as k7
import v7_crossphys_kit as k7c
import v9_fwdfrag_kit as k9
import v10_fwdfrag_kit as k10
import v11_isomer_crossphys_kit as k11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("K", nargs="?", type=int, default=64)
    ap.add_argument("threads", nargs="?", type=int, default=8)
    ap.add_argument("--n_spec", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    dev = torch.device("cpu")

    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp["inchikey14"] = sp.inchikey14.astype(str)
    # pick a molecule with several spectra
    g = sp.groupby("inchikey14").size().sort_values(ascending=False)
    key = g.index[3]
    rows = sp[sp.inchikey14 == key].head(a.n_spec)
    print("query", key, "spectra", len(rows), flush=True)

    pool = pd.read_parquet(EXT / "ahmedberatozer__casmi26-v2-pool/pool_meta.parquet", columns=["smiles"])
    rng = np.random.default_rng(0)
    cs = [str(s) for s in rng.choice(pool.smiles.values, a.K, replace=False)]
    print("cands", len(cs), flush=True)

    t0 = time.time()
    gcache, fcache, elcache = {}, {}, {}
    for s in cs:
        gcache[s] = k6.smiles_to_graph(s, max_atoms=96)
        fi = mk.enumerate_cleavage_v2(s, return_masks=True)
        fcache[s] = fi
    print("prep graph+frag per cand %.3fs" % (time.time() - t0), flush=True)
    from rdkit import Chem
    for s in cs:
        mol = Chem.MolFromSmiles(s)
        fi = fcache[s]
        if fi is not None and mol is not None:
            elcache[s] = np.array([k6.ELEM_MAP.get(x.GetAtomicNum(), 0) for x in mol.GetAtoms()][:int(fi["n_atoms"])], dtype=np.uint8)
        else:
            elcache[s] = np.zeros(1, dtype=np.uint8)

    # query tensors
    qrows = list(rows.itertuples(index=False))
    K = len(cs)
    gs = [gcache[s] for s in cs]
    gb = k6.collate_graphs(gs, dev)

    # ---------- V10 ----------
    t = time.time()
    ck = torch.load(V10D / "best_validation_v10_fwdfrag.pt", map_location=dev, weights_only=False)
    net = k10.V10TimsFwdFragGPS(ck["cfg"]).to(dev); net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    with torch.inference_mode():
        H, av, gm, adj, ae = net.encode_graphs(gb, edge_drop=0.0)
    Ag = H.shape[1]
    mr_l, ff_l, fm_l, fn_l = [], [], [], []
    for s in cs:
        fi = fcache[s]
        if fi is not None and len(fi["mass"]) > 255:
            fi = mk.enumerate_cleavage_v2(s, max_frags_out=255, return_masks=True)
        mr, ff, fm, fn = k10.build_frag_tensors_v10(fi, max_atoms=Ag, max_frags=256)
        mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
    mx = max(max(fn_l), 1)
    mret = torch.zeros((K, mx, Ag)); fft = torch.zeros((K, mx, 11)); fvt = torch.zeros((K, mx), dtype=torch.bool)
    for i in range(K):
        if fn_l[i] > 0:
            mret[i, :fn_l[i], :Ag] = torch.from_numpy(mr_l[i][:, :Ag])
            fft[i, :fn_l[i]] = torch.from_numpy(ff_l[i])
            fvt[i, :fn_l[i]] = True
    sc = np.zeros(K); ns = 0
    for r in qrows:
        prec = float(r.precursor_mz); mz = k6.array_value(r.ms2_mzs); it = k6.array_value(r.ms2_normalized_intensities)
        ad = str(r.adduct); aid = k6.adduct_to_index(ad); pol = k6.parse_pol(r.ionization_mode, ad)
        pi = 1 if pol >= 0 else -1
        cev, cek = k6.parse_ce(r.collision_energy_ev)
        _, ch = k10.get_ion_channel_offsets_v10(ad, pi)
        c10 = net.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.full((K,), float(cev)),
                                   torch.full((K,), float(cek)), torch.full((K,), float(pi)),
                                   torch.ones((K,)), torch.full((K,), float(prec)))
        p10 = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, fft, fvt, c10,
                                            torch.from_numpy(ch).unsqueeze(0).expand(K, -1))
        p10 = p10.float().numpy()
        fg = [k10.compute_frag_channel_gate(mr_l[i], elcache[s], ch)[0] if fn_l[i] > 0 else None for i, s in enumerate(cs)]
        for i in range(K):
            if fn_l[i] == 0: continue
            _, c75, _, _ = k10.score_forward_v10_multi_metric(mz, it, prec, pi, ad, fm_l[i], fg[i], p10[i, :fn_l[i], :],
                                                             ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002)
            sc[i] += c75
        ns += 1
    t_v10 = time.time() - t
    print("V10 %.2fs K=%d spec=%d  (%.1f ms/cand)" % (t_v10, K, ns, 1000 * t_v10 / K), flush=True)
    del net, ck

    # ---------- V9 ----------
    t = time.time()
    ck = torch.load(V9D / "final_v9_fwdfrag.pt", map_location=dev, weights_only=False)
    net = k9.V9TimsFwdFrag(ck["cfg"]).to(dev); net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    with torch.inference_mode():
        H, av, gm, adj = net.encode_graphs(gb, edge_drop=0.0)
    Ag = H.shape[1]
    mr_l, ff_l, fm_l, fn_l = [], [], [], []
    for s in cs:
        fi = fcache[s]
        if fi is not None and len(fi["mass"]) > 256:
            fi = mk.enumerate_cleavage_v2(s, max_frags_out=256, return_masks=True)
        mr, ff, fm, fn = k9.build_frag_tensors_from_finfo(fi, max_atoms=Ag, max_frags=256)
        mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
    mx = max(max(fn_l), 1)
    mret = torch.zeros((K, mx, Ag)); fft = torch.zeros((K, mx, 10)); fvt = torch.zeros((K, mx), dtype=torch.bool)
    for i in range(K):
        if fn_l[i] > 0:
            mret[i, :fn_l[i], :Ag] = torch.from_numpy(mr_l[i][:, :Ag])
            fft[i, :fn_l[i]] = torch.from_numpy(ff_l[i])
            fvt[i, :fn_l[i]] = True
    sc = np.zeros(K); ns = 0
    for r in qrows:
        prec = float(r.precursor_mz); mz = k6.array_value(r.ms2_mzs); it = k6.array_value(r.ms2_normalized_intensities)
        ad = str(r.adduct); aid = k6.adduct_to_index(ad); pi = 1 if k6.parse_pol(r.ionization_mode, ad) >= 0 else -1
        cev, cek = k6.parse_ce(r.collision_energy_ev)
        _, ch = k9.get_ion_channel_offsets(ad, pi)
        c9 = net.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.full((K,), float(cev)),
                                  torch.full((K,), float(cek)), torch.full((K,), float(pi)),
                                  torch.ones((K,)), torch.full((K,), float(prec)))
        p9 = net.predict_from_graph_tokens(H, av, gm, adj, mret, fft, fvt, c9,
                                           torch.from_numpy(ch).unsqueeze(0).expand(K, -1)).float().numpy()
        for i in range(K):
            if fn_l[i] == 0: continue
            c75, _, _ = k9.score_forward_merged_stein_scott(mz, it, prec, pi, ad, fm_l[i], p9[i, :fn_l[i], :],
                                                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
            sc[i] += c75
        ns += 1
    t_v9 = time.time() - t
    print("V9  %.2fs K=%d spec=%d  (%.1f ms/cand)" % (t_v9, K, ns, 1000 * t_v9 / K), flush=True)
    del net, ck

    # ---------- CP ----------
    t = time.time()
    gck = torch.load(V7G / "v7_g_xinst_final/final_model.pt", map_location=dev, weights_only=True)
    gnet = k7.V7GraphXInst(gck["cfg"]).to(dev); gnet.load_state_dict(gck["state_dict"], strict=True); gnet.eval()
    cpck = torch.load(V7D / "best_validation_crossphys.pt", map_location=dev, weights_only=False)
    cphead = k7c.V7CrossPhysHead(**cpck["cfg"]).to(dev); cphead.load_state_dict(cpck["state_dict"], strict=True); cphead.eval()
    P_CP = 48
    vrecs = []
    for r in qrows:
        prec = float(r.precursor_mz); mz = k6.array_value(r.ms2_mzs); it = k6.array_value(r.ms2_normalized_intensities)
        ad = str(r.adduct); pi = 1 if k6.parse_pol(r.ionization_mode, ad) >= 0 else -1
        cev, cek = k6.parse_ce(r.collision_energy_ev)
        meta4 = k6.build_meta_v4(prec, cev, cek, pi); aid = k6.adduct_to_index(ad)
        m48, i48 = mz, it
        if len(m48) > P_CP:
            top = np.argsort(-i48)[:P_CP]; top.sort(); m48, i48 = m48[top], i48[top]
        L48 = len(m48); pk48 = np.zeros((P_CP, 4), np.float32)
        pk48[:L48, 0] = m48 / 1000.0
        pk48[:L48, 1] = np.sqrt(np.clip(i48, 0, 1))
        pk48[:L48, 2] = np.log1p(100.0 * np.clip(i48, 0, 1)) / math.log1p(100.0)
        pk48[:L48, 3] = np.maximum(0.0, prec - m48) / 1000.0
        vrecs.append((pk48, L48, meta4, aid, m48, i48, prec, pi, ad))
    with torch.inference_mode():
        ha, av, _, _, _ = k7c.extract_v7g_graph_tokens(gnet, gb)
    haf = ha.float(); Ag = haf.shape[1]
    from rdkit.Chem import rdMolDescriptors
    ft = k6.parse_formula_targets([rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in cs])[0]
    x4 = torch.from_numpy(np.stack([v[0] for v in vrecs]))
    l4 = torch.tensor([v[1] for v in vrecs], dtype=torch.long)
    m4 = torch.from_numpy(np.stack([v[2] for v in vrecs]))
    a4 = torch.tensor([v[3] for v in vrecs], dtype=torch.long)
    with torch.inference_mode():
        hp_b, pv_b, _, _, _, fp_b, ql_b = k7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
    wq4 = torch.softmax(ql_b.float(), dim=0).numpy()
    sccp = np.zeros(K)
    for bi, (pk48, L48, meta4, aid, m48, i48, prec, pi, ad) in enumerate(vrecs):
        fl1 = (fp_b[bi:bi+1].float() - ft).abs().mean(dim=-1)
        pf_np = np.zeros((K, P_CP, Ag, 6), np.float32); pp_np = np.zeros((K, P_CP, 4), np.float32)
        ms_np = np.zeros((K, 4), np.float32); cm_np = np.zeros((K, 3), np.float32)
        for ci, s in enumerate(cs):
            fi = fcache[s]
            na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
            cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pi, ad, fi, ppm_sigma=7.0)
            ms_np[ci] = [cal, raw_m, cov1, fexp]
            nf = float(len(fi["mass"])) if fi is not None else 0.0
            nr = float(fi["n_rings"]) if fi is not None else 0.0
            cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
            if L48 > 0 and na > 0:
                pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pi, ad, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                pf_np[ci, :L48, :na, :] = pf[:, :na, :]; pp_np[ci, :L48, :] = pp
        ms_t = torch.from_numpy(ms_np); cm_t = torch.from_numpy(cm_np)
        cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1).expand(K, 1), cm_t], dim=-1)
        hp_r = hp_b[bi:bi+1].float().expand(K, P_CP, -1); pv_r = pv_b[bi:bi+1].expand(K, P_CP)
        with torch.inference_mode():
            scc, _ = cphead(hp_r, pv_r, haf, av, torch.from_numpy(pf_np), torch.from_numpy(pp_np), cphys, ms_t[:, 0])
        sccp += float(wq4[bi]) * scc.float().numpy()
        ns += 1
    t_cp = time.time() - t
    print("CP  %.2fs K=%d spec=%d  (%.1f ms/cand)" % (t_cp, K, ns, 1000 * t_cp / K), flush=True)
    del gnet, cphead, gck, cpck

    # ---------- V11 ----------
    t = time.time()
    ck = torch.load(V11D / "best_validation_v11_isomercross.pt", map_location=dev, weights_only=False)
    net = k11.V11MultiSpecIsomerCrossPhys(ck["cfg"]).to(dev); net.load_state_dict(ck["state_dict"], strict=True); net.eval()
    aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
    for r in qrows:
        prec = float(r.precursor_mz); mzs.append(k6.array_value(r.ms2_mzs)); its.append(k6.array_value(r.ms2_normalized_intensities))
        ad = str(r.adduct); aids.append(k6.adduct_to_index(ad)); pols.append(1 if k6.parse_pol(r.ionization_mode, ad) >= 0 else -1)
        cev, cek = k6.parse_ce(r.collision_energy_ev); ces.append(cev); ceks.append(cek); precs.append(prec)
    sel = k11.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
    sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
    pk = k11.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
    mpl = max(int(pk["pk_valid"].sum()), 1)
    sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0) for k, v in pk.items()}
    frags = []
    for s in cs:
        fi = fcache[s]
        if fi is not None and len(fi["mass"]) > 191:
            fi = mk.enumerate_cleavage_v2(s, max_frags_out=191, return_masks=True)
        frags.append(k11.build_v11_frag_arrays(fi, max_atoms=96, max_frags=192))
    mf = max(max(f[4] for f in frags), 1)
    mr = torch.zeros((K, mf, 96)); fm = torch.zeros((K, mf)); fc = torch.zeros((K, mf))
    fd = torch.zeros((K, mf), dtype=torch.uint8); fv = torch.zeros((K, mf), dtype=torch.bool)
    for ci, (A, B, C, D, fn) in enumerate(frags):
        if fn > 0:
            mr[ci, :fn] = torch.from_numpy(A); fm[ci, :fn] = torch.from_numpy(B)
            fc[ci, :fn] = torch.from_numpy(C); fd[ci, :fn] = torch.from_numpy(D); fv[ci, :fn] = True
    with torch.inference_mode():
        lg, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
    t_v11 = time.time() - t
    print("V11 %.2fs K=%d spec=%d  (%.1f ms/cand)" % (t_v11, K, len(sel), 1000 * t_v11 / K), flush=True)

    print(json.dumps(dict(K=K, threads=a.threads, v10=t_v10, v9=t_v9, cp=t_cp, v11=t_v11)))


main()
