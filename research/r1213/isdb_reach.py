"""Reach of ISDB rules on the 400 visible test molecules (timsTOF; hidden set is a different 400 of the same kind).
Lists = analysis/uniqpost/runs/commit/submission.csv (11-27 stack; rank-1 mostly = today's). Same-formula challengers only.
Out: research/r1213/isdb_reach.json"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'research/r1213'); import isdb_core as ic
from rdkit import Chem, RDLogger; from rdkit.Chem import rdMolDescriptors; RDLogger.DisableLog('rdApp.*')
P = ic.Pack('research/r1213/pack'); T = pd.read_parquet('data/test.parquet'); S = pd.read_csv('analysis/uniqpost/runs/commit/submission.csv')
def kf(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return None, None
    try: return Chem.MolToInchiKey(m)[:14], rdMolDescriptors.CalcMolFormula(m)
    except Exception: return None, None
Tg = {k: g for k, g in T.groupby('molecule_id')}; rows = []
for mid, sm in zip(S.molecule_id, S.smiles):
    g = Tg[mid]; q = ic.mol_queries([(r.adduct, r.precursor_mz, r.ms2_mzs, r.ms2_normalized_intensities) for r in g.itertuples()])
    L = sm.split(';')[:25]; KF = [kf(s) for s in L[:5]]
    r = dict(mid=mid, has_q=bool(q), adducts=','.join(sorted(set(g.adduct))))
    if q:
        cos = [ic.isdb_cos(P, q, k) if k else np.nan for k, _ in KF]
        r.update(lead_cov=bool(np.isfinite(cos[0])), lead_cos=cos[0], top5_cov=int(np.isfinite(cos).sum()))
        same = [j for j in range(1, len(KF)) if KF[j][1] and KF[j][1] == KF[0][1] and np.isfinite(cos[j])]
        if same:
            j = max(same, key=lambda j: cos[j]); r.update(chal_rank=j + 1, chal_cos=cos[j])
        r['memb_fire'] = (not r['lead_cov']) and bool(same)
        lead = 0.0 if not r['lead_cov'] else cos[0]
        r['vote_fire'] = bool(same) and cos[j] >= 0.3 and cos[j] - lead >= 0.1
        r['voteu_fire'] = r['vote_fire'] and not r['lead_cov']
        r['vote_both_fire'] = r['vote_fire'] and r['lead_cov']
        M = list(q.values())[0][0]; w = P.window(M, 10)
        r['isdb_in_window'] = len(w)
        inl = {k for k, _ in (kf(s) for s in L)}
        cw = [(ic.isdb_cos(P, q, P.ik[i]), P.ik[i]) for i in w]
        cw = [x for x in cw if np.isfinite(x[0])]
        if cw:
            b = max(cw); r.update(win_best_cos=b[0], win_best_in_list=b[1] in inl)
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv('research/r1213/isdb_reach_rows.csv', index=False)
Q = D[D.has_q]
out = dict(molecules=len(D), with_MH_or_MmH=int(D.has_q.sum()), leader_in_isdb=int(Q.lead_cov.sum()), top5_any_cov=int((Q.top5_cov > 0).sum()),
           memb_fires=int(Q.memb_fire.sum()), vote_fires_all=int(Q.vote_fire.sum()), voteu_fires=int(Q.voteu_fire.sum()),
           vote_both_covered_fires=int(Q.vote_both_fire.sum()),
           isdb_window_median=float(Q.isdb_in_window.median()), win_best_cos_ge05=int((Q.win_best_cos >= 0.5).sum()),
           win_best_ge05_not_in_list=int(((Q.win_best_cos >= 0.5) & (Q.win_best_in_list == False)).sum()),
           leader_cos_median=float(Q.lead_cos.median()))
print(json.dumps(out, indent=1)); json.dump(out, open('research/r1213/isdb_reach.json', 'w'), indent=1)
