"""V9 per-spectrum scores on the REAL test set (data/test.parquet).

Candidates per molecule = frozen list in analysis/deepseek/p524_kaggle_out/submission.csv
(the deployed ranker's own candidate list, ranked). No truth exists, so this arm measures
only rank-1 mechanics: how often the 6 aggregators disagree with each other / with the
deployed order, and whether aggregation is stable under jitter.

Output: analysis/deepseek/r6_agg/v9_test_scores.pkl
"""
import json, os, sys, time, pickle
import numpy as np
import pandas as pd
import torch

ROOT = r"C:\Users\adity\Downloads\Enveda"
B = os.path.join(ROOT, "ext", "jnliang__casmi26-scorer-v9-fwdfrag")
OUT = os.path.join(ROOT, "analysis", "deepseek", "r6_agg")
sys.path.insert(0, B)
import v6_phys_kit as k6
import magma_v2_kit as mk
import v9_fwdfrag_kit as k9

torch.set_num_threads(2)
torch.set_grad_enabled(False)
dev = torch.device("cpu")
N_MOL = int(os.environ.get("AG_NMOL", "999"))
MAXC = int(os.environ.get("AG_MAXC", "26"))

sub = pd.read_csv(os.path.join(ROOT, "analysis", "deepseek", "p524_kaggle_out", "submission.csv"))
sp = pd.read_parquet(os.path.join(ROOT, "data", "test.parquet"))
sp["molecule_id"] = sp.molecule_id.astype(str)
want = [m for m in sub.molecule_id.astype(str) if m in set(sp.molecule_id)]
if N_MOL < len(want):
    want = want[:N_MOL]
print("mols", len(want), flush=True)

cand_map = {}
for r in sub.itertuples(index=False):
    cand_map[str(r.molecule_id)] = [s for s in str(r.smiles).split(";") if s][:MAXC]

t0 = time.time()
all_smis = set(s for m in want for s in cand_map.get(m, []))
print("unique cand smiles", len(all_smis), flush=True)
gcache, fcache = {}, {}
for s in all_smis:
    try:
        gcache[s] = k6.smiles_to_graph(s, max_atoms=96)
        fcache[s] = mk.enumerate_cleavage_v2(s, return_masks=True)
    except Exception:
        gcache[s] = None; fcache[s] = None
print("prep %.1fs" % (time.time() - t0), flush=True)

ck = torch.load(os.path.join(B, "final_v9_fwdfrag.pt"), map_location=dev, weights_only=False)
net = k9.V9TimsFwdFrag(ck["cfg"]).to(dev)
net.load_state_dict(ck["state_dict"], strict=True); net.eval()

gsp = sp.groupby("molecule_id")
recs = []
with torch.inference_mode():
    for mi, mid in enumerate(want):
        rows = gsp.get_group(mid)
        cs = [s for s in cand_map.get(mid, []) if gcache.get(s) is not None and fcache.get(s) is not None]
        if len(cs) < 2:
            continue
        K = len(cs)
        gs = [gcache[s] for s in cs]
        gb = k6.collate_graphs(gs, dev)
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
        S = np.zeros((len(rows), K))
        conds = []
        for si, r in enumerate(rows.itertuples(index=False)):
            prec = float(r.precursor_mz)
            mz = k6.array_value(r.ms2_mzs); itv = k6.array_value(r.ms2_normalized_intensities)
            ad = str(r.adduct); aid = k6.adduct_to_index(ad)
            pi = 1 if k6.parse_pol(r.ionization_mode, ad) >= 0 else -1
            cev, cek = k6.parse_ce(r.collision_energy_ev)
            _, ch = k9.get_ion_channel_offsets(ad, pi)
            c9 = net.encode_condition(torch.full((K,), aid, dtype=torch.long), torch.full((K,), float(cev)),
                                      torch.full((K,), float(cek)), torch.full((K,), float(pi)),
                                      torch.ones((K,)), torch.full((K,), float(prec)))
            p9 = net.predict_from_graph_tokens(H, av, gm, adj, mret, fft, fvt, c9,
                                               torch.from_numpy(ch).unsqueeze(0).expand(K, -1)).float().numpy()
            for i in range(K):
                if fn_l[i] == 0:
                    continue
                c75, _, _ = k9.score_forward_merged_stein_scott(mz, itv, prec, pi, ad, fm_l[i],
                                                                p9[i, :fn_l[i], :], ppm_tol=15.0,
                                                                merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75)
                S[si, i] = c75
            conds.append((str(r.ionization_mode), ad, str(r.collision_energy_ev)))
        recs.append({"key": mid, "conds": conds, "smiles": cs, "S": S})
        if (mi + 1) % 10 == 0:
            print("%d/%d %.0fs" % (mi + 1, len(want), time.time() - t0), flush=True)

pickle.dump(recs, open(os.path.join(OUT, "v9_test_scores.pkl"), "wb"), protocol=4)
print("saved", len(recs), "recs %.1fs" % (time.time() - t0))
