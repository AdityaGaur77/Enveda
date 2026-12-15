"""V10 per-spectrum scores on the leak-clean extlib2 bench (mirrors the deployed V10 block).

Output: analysis/deepseek/r6_agg/v10_ext_scores.pkl
"""
import json, os, sys, time, pickle
import numpy as np
import pandas as pd
import torch

ROOT = r"C:\Users\adity\Downloads\Enveda"
B = os.path.join(ROOT, "ext", "jnliang__casmi26-scorer-v10-fwdfrag")
OUT = os.path.join(ROOT, "analysis", "deepseek", "r6_agg")
sys.path.insert(0, B)
import v6_phys_kit as k6
import magma_v2_kit as mk
import v10_fwdfrag_kit as k10
from rdkit import Chem

torch.set_num_threads(2)
torch.set_grad_enabled(False)
dev = torch.device("cpu")
N_MOL = int(os.environ.get("AG_NMOL", "999"))

df = pd.read_parquet(os.path.join(OUT, "bench_ext.parquet"))
if N_MOL < len(df):
    df = df.head(N_MOL)
print("mols", len(df), flush=True)

t0 = time.time()
gcache, fcache = {}, {}
all_smis = set(s for ss in df.cands for s in [c["smiles"] for c in json.loads(ss)])
print("unique cand smiles", len(all_smis), flush=True)
for s in all_smis:
    try:
        gcache[s] = k6.smiles_to_graph(s, max_atoms=96)
        fcache[s] = mk.enumerate_cleavage_v2(s, return_masks=True)
    except Exception:
        gcache[s] = None; fcache[s] = None
elcache = {}
for s in all_smis:
    mol = Chem.MolFromSmiles(s)
    fi = fcache.get(s)
    if fi is not None and mol is not None:
        elcache[s] = np.array([k6.ELEM_MAP.get(x.GetAtomicNum(), 0) for x in mol.GetAtoms()][:int(fi["n_atoms"])], dtype=np.uint8)
    else:
        elcache[s] = np.zeros(1, dtype=np.uint8)
print("prep %.1fs" % (time.time() - t0), flush=True)

ck = torch.load(os.path.join(B, "best_validation_v10_fwdfrag.pt"), map_location=dev, weights_only=False)
net = k10.V10TimsFwdFragGPS(ck["cfg"]).to(dev)
net.load_state_dict(ck["state_dict"], strict=True); net.eval()

recs = []
with torch.inference_mode():
    for mi, row in enumerate(df.itertuples(index=False)):
        cands = json.loads(row.cands)
        specs = json.loads(row.spectra)
        keep = [c for c in cands if gcache.get(c["smiles"]) is not None and fcache.get(c["smiles"]) is not None]
        if len(keep) < 2 or not any(c["truth"] for c in keep):
            continue
        cs = [c["smiles"] for c in keep]
        K = len(cs)
        gs = [gcache[s] for s in cs]
        gb = k6.collate_graphs(gs, dev)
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
        S = np.zeros((len(specs), K))
        conds = []
        for si, sp in enumerate(specs):
            prec = float(sp["prec"]); mz = np.asarray(sp["mz"], float); itv = np.asarray(sp["it"], float)
            ad = str(sp["adduct"]); aid = k6.adduct_to_index(ad)
            pi = 1 if k6.parse_pol(sp["mode"], ad) >= 0 else -1
            _, ch = k10.get_ion_channel_offsets_v10(ad, pi)
            c10 = net.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.zeros((K,)),
                                       torch.zeros((K,)), torch.full((K,), float(pi)),
                                       torch.ones((K,)), torch.full((K,), float(prec)))
            p10 = net.predict_from_graph_tokens(H, av, gm, adj, ae, mret, fft, fvt, c10,
                                                torch.from_numpy(ch).unsqueeze(0).expand(K, -1)).float().numpy()
            fg = [k10.compute_frag_channel_gate(mr_l[i], elcache[cs[i]], ch)[0] if fn_l[i] > 0 else None for i in range(K)]
            for i in range(K):
                if fn_l[i] == 0:
                    continue
                _, c75, _, _ = k10.score_forward_v10_multi_metric(mz, itv, prec, pi, ad, fm_l[i], fg[i],
                                                                  p10[i, :fn_l[i], :], ppm_tol=15.0,
                                                                  merge_da=0.003, obs_min_rel=0.002)
                S[si, i] = c75
            conds.append((str(sp["mode"]), ad, sp["instrument"], len(sp["mz"])))
        recs.append({"key": row.key, "conds": conds, "cands": keep, "S": S})
        if (mi + 1) % 5 == 0:
            print("%d/%d %.0fs" % (mi + 1, len(df), time.time() - t0), flush=True)

pickle.dump(recs, open(os.path.join(OUT, "v10_ext_scores.pkl"), "wb"), protocol=4)
print("saved", len(recs), "recs %.1fs" % (time.time() - t0))
