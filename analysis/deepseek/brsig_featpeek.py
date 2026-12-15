import pickle
import numpy as np

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
F = pickle.load(open(W + "brsig_feats_gl.pkl", "rb"))
import pandas as pd
B = pd.read_pickle(W + "brsig_bench.pkl")
truth = {str(r.qk): (str(r.truth), list(r.smis)[:25] if hasattr(r, "smis") else None) for r in B.itertuples(index=False)}
S = {}
for pkl in ("r5_scores_300.pkl", "r5_scores_300_extra.pkl", "r8_tims_scores_300.pkl"):
    for r in pd.read_pickle(W + pkl)["rows"]:
        S[str(r["qk"])] = r

n_cand = []
sim_truth, sim_other = [], []
cov_truth, cov_other = [], []
for qk, cands in F.items():
    if qk not in truth:
        continue
    t = truth[qk][0]
    for smi, rec in cands.items():
        if rec["gl"] is None:
            continue
        n_cand.append(1)
        if smi in S[qk]["smiles"] and S[qk]["keys"][list(S[qk]["smiles"]).index(smi)] == t:
            sim_truth.append(rec["gl"])
            cov_truth.append(rec["gl_cov"])
        else:
            sim_other.append(rec["gl"])
            cov_other.append(rec["gl_cov"])
print("scored (qk,smi) pairs:", len(n_cand))
print("GL sim: truth-in-top25 n=%d mean %.4f | others n=%d mean %.4f" % (
    len(sim_truth), np.mean(sim_truth) if sim_truth else -1, len(sim_other), np.mean(sim_other) if sim_other else -1))
print("GL cov: truth mean %.4f | others mean %.4f" % (
    np.mean(cov_truth) if cov_truth else -1, np.mean(cov_other) if cov_other else -1))
r = np.asarray(sim_truth) if sim_truth else np.asarray([0.0])
print("truth sim quantiles:", np.round(np.quantile(r, [0.1, 0.25, 0.5, 0.75, 0.9]), 4))
ro = np.asarray(sim_other)
print("other sim quantiles:", np.round(np.quantile(ro, [0.1, 0.25, 0.5, 0.75, 0.9]), 4))
