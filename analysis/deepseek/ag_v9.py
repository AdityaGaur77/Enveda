"""Direct e160-scorer (V9-TIMS-FwdFrag) per-spectrum measurement on a bench_mix subset.

Outputs per-spectrum score matrices + aggregator comparison JSON. CPU only, small N.
"""
import json, os, sys, time, math, pickle
import numpy as np
import torch

ROOT = r"C:\Users\adity\Downloads\Enveda"
B = os.path.join(ROOT, "ext", "jnliang__casmi26-scorer-v9-fwdfrag")
OUT = os.path.join(ROOT, "analysis", "deepseek", "r6_agg")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, B)
import v6_phys_kit as kit6
import magma_v2_kit as mk
import v9_fwdfrag_kit as v9k

torch.set_num_threads(2)
dev = "cpu"
N = int(os.environ.get("AG_N", "24"))
ck = torch.load(os.path.join(B, "final_v9_fwdfrag.pt"), map_location=dev, weights_only=False)
net = v9k.V9TimsFwdFrag(ck["cfg"]).to(dev)
net.load_state_dict(ck["state_dict"], strict=True); net.eval()

bench = json.load(open(os.path.join(ROOT, "work", "r1bench", "bench_mix.json")))

def build(S):
    """S: scores (n_spec,K). Return metrics dict for this molecule."""
    pass

recs = []
t0 = time.time()
with torch.inference_mode():
    for mi, m in enumerate(bench[:N]):
        cands = m["cands"]
        smis = [c["smiles"] for c in cands]
        truth = [i for i, c in enumerate(cands) if c["truth"]]
        if not truth: continue
        ti = truth[0]
        # graphs + frags
        gs, vg, fmas, fmg, fnl, mret = [], [], [], [], [], []
        ok = True
        for s in smis:
            try:
                g = kit6.smiles_to_graph(s, max_atoms=96)
                fi = mk.enumerate_cleavage_v2(s, return_masks=True)
                mr, ff, fm, fn = v9k.build_frag_tensors_from_finfo(fi, max_atoms=96, max_frags=256)
            except Exception:
                ok = False; break
            gs.append(g); vg.append(True); fmas.append(fm); fmg.append(ff); fnl.append(fn); mret.append(mr)
        if not ok or sum(vg) < 2: continue
        K = len(smis)
        gb = kit6.collate_graphs(gs, torch.device(dev))
        H, av, gm, adj = net.encode_graphs(gb)
        Ag = H.shape[1]
        max_k = max(max(fnl), 1)
        mret_t = torch.zeros((K, max_k, Ag), dtype=torch.float32)
        fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32)
        fvt_t = torch.zeros((K, max_k), dtype=torch.bool)
        for ci in range(K):
            fn = fnl[ci]
            if fn > 0:
                mr = mret[ci][:, :Ag]
                mret_t[ci, :fn, :Ag] = torch.from_numpy(mr)
                fft_t[ci, :fn] = torch.from_numpy(fmg[ci])
                fvt_t[ci, :fn] = True
        rows = []
        for r in m["spectra"]:
            try:
                prec = float(r["prec"])
                mz = np.asarray(r["mz"], float).reshape(-1)
                it = np.asarray(r["it"], float).reshape(-1)
                if len(mz) != len(it) or len(mz) < 2: continue
                ad = str(r["adduct"] or "")
                aid = kit6.adduct_to_index(ad)
                pol_f = kit6.parse_pol(r["mode"], ad)
                pol_i = 1 if pol_f >= 0 else -1
                cev, cek = kit6.parse_ce(r["ce_ev"])
                rows.append((mz, it, prec, ad, aid, pol_i, cev, cek))
            except Exception:
                continue
        if not rows: continue
        S = np.zeros((len(rows), K), dtype=np.float64)
        _, ch_act = v9k.get_ion_channel_offsets("[M+H]+", 1)  # will recompute per row
        for si, (mz, it, prec, ad, aid, pol_i, cev, cek) in enumerate(rows):
            _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
            cond = net.encode_condition(
                torch.full((K,), aid, dtype=torch.long),
                torch.full((K,), float(cev), dtype=torch.float32),
                torch.full((K,), float(cek), dtype=torch.float32),
                torch.full((K,), float(pol_i), dtype=torch.float32),
                torch.ones((K,), dtype=torch.float32),
                torch.full((K,), float(round(prec, 1)), dtype=torch.float32))
            pred = net.predict_from_graph_tokens(H, av, gm, adj, mret_t, fft_t, fvt_t, cond,
                                                 torch.from_numpy(ch_act).unsqueeze(0).expand(K, -1))
            p = pred.float().cpu().numpy()
            for ci in range(K):
                if fnl[ci] == 0: continue
                c75, _, _ = v9k.score_forward_merged_stein_scott(mz, it, prec, pol_i, ad, fmas[ci], p[ci, :fnl[ci], :])
                S[si, ci] = c75
        recs.append({"mid": m["mid"], "S": S, "ti": ti, "ns": len(rows)})
        if (mi+1) % 5 == 0:
            print(f"{mi+1}/{N} mols, {time.time()-t0:.0f}s", flush=True)

pickle.dump(recs, open(os.path.join(OUT, "v9_recs.pkl"), "wb"), protocol=4)
print("saved", len(recs), "recs", round(time.time()-t0,1), "s")
