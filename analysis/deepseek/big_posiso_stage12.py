"""big_posiso steps 1-3: the truth vs the list it would be cut from.

Design. Class 3 = the truth is in no candidate list. The only leak-free way to build a class-3
population large enough to measure is the truth-DELETION intervention: take a leak-free molecule whose
truth IS in the hardbench pool window, delete the truth row, and ask whether the truth is a positional
isomer of what remains (rank 1 / top 3). The truth is used only to evaluate, so nothing is leaked.
The hidden class-3 share then rescales the reach: reachable = 0.42 x 125 x share.

Populations
  A  all hardbench with truth in the +/-10 ppm cap (n~2900)          <- the intervention
  B  stratum t
  C  hardbench with truth NOT in the cap (n~90)  <- true class 3 by mass exclusion, reported separately
Leak-free (sanpier validation split NP + timsTOF); no model is trained.
"""
import os, json, sys, time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

ROOT = r'C:\Users\adity\Downloads\Enveda'
HB = os.path.join(ROOT, 'work', 'hardbench')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
B = pd.read_parquet(os.path.join(HB, 'bench_hard.parquet'))
RK = pd.read_parquet(os.path.join(OUT, 'posiso_fusrank.parquet'))

_c = {}
def M(s):
    if s not in _c:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            _c[s] = None
        else:
            m2 = Chem.Mol(m); Chem.RemoveStereochemistry(m2)
            try:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m2, includeChirality=False)
            except Exception:
                sc = ''
            try:
                sd = Chem.MurckoDecompose(m2)
                sd = sd if isinstance(sd, str) else Chem.MolToSmiles(sd)
            except Exception:
                sd = ''
            _c[s] = dict(
                can=Chem.MolToSmiles(m2),
                formula=rdMolDescriptors.CalcMolFormula(m2),
                scaf=sc,
                side=sorted([x for x in sd.split('.') if x]),
                fp=rdMolDescriptors.GetMorganFingerprintAsBitVect(m2, 2, nBits=2048),
                env1=dict(rdMolDescriptors.GetMorganFingerprint(m2, 1, useCounts=True, useChirality=False).GetNonzeroElements()),
                env2=dict(rdMolDescriptors.GetMorganFingerprint(m2, 2, useCounts=True, useChirality=False).GetNonzeroElements()),
            )
    return _c[s]

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2: return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0.0
    return o

CAP = RK.set_index('mid')
t0 = time.time()
rows = []
for k, (mid, gg) in enumerate(B.groupby('mid', sort=False)):
    g = gg.reset_index(drop=True)
    s = np.column_stack([z(g[c].values) for c in ('rr8', 'pop', 'nn_ctrl', 'frag_def')]).sum(1)
    ti = int(np.where(g.is_truth.values == 1)[0][0])
    T = M(g.smiles.values[ti])
    if T is None:
        continue
    keep = np.arange(len(g)) != ti
    cand = g[keep].reset_index(drop=True).iloc[np.argsort(-s[keep], kind='stable')]
    rec = dict(mid=mid, n=len(cand), stratum=str(CAP.loc[mid, 'stratum']),
               in_cap=bool(CAP.loc[mid, 'truth_in_cap']), fusrank=int(CAP.loc[mid, 'fusrank']))
    # last row that is truth? (already dropped)
    same_f = []
    for j, (smi, istr) in enumerate(zip(cand.smiles.values, cand.is_truth.values)):
        C = M(smi)
        if C is None:
            continue
        d = dict(j=j, smi=smi, tt=DataStructs.TanimotoSimilarity(T['fp'], C['fp']),
                 feq=(C['formula'] == T['formula']), seq=(C['scaf'] == T['scaf'] and C['scaf'] != ''),
                 side=(C['side'] == T['side']), e1=(C['env1'] == T['env1']), e2=(C['env2'] == T['env2']),
                 ident=(C['can'] == T['can']))
        rec.setdefault('cands', []).append(d)
        if d['feq']:
            same_f.append(d)
    rec['n_same_formula'] = len(same_f)
    rec.setdefault('cands', [])
    rec['top3_same'] = [d for d in rec['cands'] if d['j'] < 3 and d['feq']]
    rec['top1_same'] = [d for d in rec['cands'] if d['j'] < 1 and d['feq']]
    # best same-formula member by Tanimoto (whole list) and within top-3
    for tag in ('all', 'top3', 'top1'):
        sub = same_f if tag == 'all' else ([d for d in rec['cands'] if d['j'] < (3 if tag == 'top3' else 1) and d['feq']])
        if sub:
            b = max(sub, key=lambda d: d['tt'])
            rec[f'best_{tag}'] = dict(j=b['j'], tt=b['tt'], seq=b['seq'], side=b['side'],
                                      e1=b['e1'], e2=b['e2'], ident=b['ident'])
            # positional = same formula + same Murcko scaffold + same sidechain multiset OR same r1 env multiset
            rec[f'pos_{tag}'] = bool(b['seq'] and (b['side'] or b['e1']))
        else:
            rec[f'best_{tag}'] = None
            rec[f'pos_{tag}'] = False
    rec['max_tt'] = max([d['tt'] for d in rec['cands']]) if rec['cands'] else 0.0
    rec['max_tt_same'] = max([d['tt'] for d in same_f]) if same_f else 0.0
    rows.append(rec)
    if (k + 1) % 500 == 0:
        print('done', k + 1, f'{time.time()-t0:.0f}s', flush=True)

# ---------------- report
def pct(x):
    return round(100.0 * float(np.mean(x)), 2) if len(x) else None

def summary(sub, name):
    out = dict(pop=name, n=len(sub))
    if not len(sub): return out
    out['n_same_formula_med'] = float(np.median([r['n_same_formula'] for r in sub]))
    out['has_same_formula'] = pct([r['n_same_formula'] > 0 for r in sub])
    out['max_tt_same_med'] = float(np.median([r['max_tt_same'] for r in sub]))
    out['best_top1_tt_med'] = float(np.median([r['best_top1']['tt'] for r in sub if r['best_top1']]))
    out['scaffold_match_top3'] = pct([bool(r['best_top3']) and r['best_top3']['seq'] for r in sub])
    out['env1_match_top3'] = pct([bool(r['best_top3']) and r['best_top3']['e1'] for r in sub])
    out['positional_top3'] = pct([r['pos_top3'] for r in sub])
    out['positional_top1'] = pct([r['pos_top1'] for r in sub])
    out['positional_all'] = pct([r['pos_all'] for r in sub])
    out['env1_share_all'] = pct([bool(r['best_all']) and r['best_all']['e1'] for r in sub])
    return out

allrec = rows
A = [r for r in allrec if r['in_cap']]
C = [r for r in allrec if not r['in_cap']]
T3 = [r for r in allrec if r['fusrank'] > 25]
res = dict(
    A=summary(A, 'A truth in cap'),
    np=summary([r for r in A if r['stratum'] == 'np'], 'A/np'),
    tims=summary([r for r in A if r['stratum'] == 'tims'], 'A/tims'),
    T3=summary(T3, 'A fusrank>25 (cut by the scorer)'),
    Tims3=summary([r for r in T3 if r['stratum'] == 'tims'], 'A/tims fusrank>25'),
    C=summary(C, 'C truth outside +/-10 ppm cap'),
    C_np=summary([r for r in C if r['stratum'] == 'np'], 'C/np'),
    C_tims=summary([r for r in C if r['stratum'] == 'tims'], 'C/tims'),
)
json.dump(res, open(os.path.join(OUT, 'posiso_stage12.json'), 'w'), indent=2)
for k, v in res.items():
    print(k, json.dumps(v))
pd.DataFrame([{k: v for k, v in r.items() if k not in ('cands',)} for r in allrec]).to_json(
    os.path.join(OUT, 'posiso_stage12_rows.json'), orient='records')
print('total', len(allrec), f'{time.time()-t0:.0f}s')
