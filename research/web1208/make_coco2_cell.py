"""Builds research/web1208/deep_cell_coco2.py = deep_cell_coco.py + V10 arm; decision s = 0.25 z(CP) + z(V10) (T6 fit-best)."""
s = open('research/web1208/deep_cell_coco.py', encoding='utf8').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
rep("# ===== ours (p531co): COCONUT same-formula rescoring (CP+V11)", "# ===== ours (p531co2): COCONUT same-formula rescoring (0.25 CP + V10)")
rep("DP_WEAK_ONLY = True", "DP_W = dict(cp=0.25, v11=0.0, v10=1.0)   # T6 (209 NP pools, slots 2-11): CP+V11 .288, V10 .333, .25CP+V10 .339\nDP_WEAK_ONLY = True")
rep("""             v11bv=f('best_validation_v11_isomercross.pt'), v11fn=f('final_v11_isomercross.pt'),""",
    """             v11bv=f('best_validation_v11_isomercross.pt'), v11fn=f('final_v11_isomercross.pt'),
             v10bv=f('best_validation_v10_fwdfrag.pt'), v10fn=f('final_v10_fwdfrag.pt'),""")
rep("""    for d in (_DPP(paths['v11bv']).parent, _DPP(paths['cp']).parent, _DPP(paths['v7g']).parent.parent):""",
    """    for d in (_DPP(paths['v10bv']).parent, _DPP(paths['v11bv']).parent, _DPP(paths['cp']).parent, _DPP(paths['v7g']).parent.parent):""")
rep("""    import v11_isomer_crossphys_kit as k11
""", """    import v11_isomer_crossphys_kit as k11
    import v10_fwdfrag_kit as k10
    v10 = []
    for p in (paths['v10bv'], paths.get('v10fn')):   # e160 V10 = mean over the two seeds
        if p:
            ck = torch.load(p, map_location='cpu', weights_only=False)
            n = k10.V10TimsFwdFragGPS(ck['cfg']); n.load_state_dict(ck['state_dict'], strict=True); n.eval()
            v10.append(n)
    _DPW.update(k10=k10, v10=v10)
""")
rep("""    cp.to(dev); g.to(dev)
""", """    cp.to(dev); g.to(dev)
    for n in _DPW['v10']:
        n.to(dev)
""")
rep("""def _dp_pool_init(paths, threads):""", '''def _dp_v10(cs, rows):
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


def _dp_pool_init(paths, threads):''')
rep("""        r['cp'] = list(cpl) + [float(cpo[i]) for i in keep]
""", """        r['cp'] = list(cpl) + [float(cpo[i]) for i in keep]
        r['v10'] = _dp_v10(list(L) + [s for _, s in outs], rows)
""")
rep("""    s = _dp_z(r['cp']) + _dp_z(r['v11'])""", """    s = DP_W['cp'] * _dp_z(r['cp']) + DP_W['v11'] * _dp_z(r['v11']) + DP_W['v10'] * _dp_z(r['v10'])""")
rep("""        audit.update(n_fired=len(fired), fired=fired[:60])""",
    """        audit.update(n_fired=len(fired), fired=fired[:60],
                     n_v10_ok=sum(bool(_dpn.isfinite(r.get('v10', [_dpn.nan])).any()) for r in res if 'err' not in r))""")
open('research/web1208/deep_cell_coco2.py', 'w', encoding='utf8').write(s)
print('ok')
