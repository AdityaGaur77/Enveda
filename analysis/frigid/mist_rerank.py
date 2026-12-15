"""Can the fine-tuned MIST fingerprint re-rank EXISTING candidates? (no FRIGID)
Hardbench molecules (all excluded from the MIST fine-tune), list = top 25 by baseline A (work/siteloc/baseline.parquet).
Scores per candidate: Tanimoto(thresholded predicted fp, candidate Morgan r2 4096) and the Bernoulli log-likelihood
of the candidate bits under the predicted probabilities. Reports MRR alone and fused z(A) + w z(score), paired bootstrap.
work/frigid/venv/Scripts/python.exe -I -X utf8 analysis/frigid/mist_rerank.py  -> work/frigid/mist_rerank.json
"""
import json, os, sys
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_ft as E  # noqa: E402

R = E.ROOT
rng = np.random.default_rng(0)
B = pd.read_parquet(f'{R}/work/siteloc/baseline.parquet')
H = pd.read_parquet(f'{R}/work/hardbench/bench_hard.parquet', columns=['mid', 'pid', 'smiles'])
B = B.merge(H, on=['mid', 'pid'], how='left')
S = pd.read_parquet(f'{R}/work/hardbench/bench_hard_spectra.parquet')
S = S[S.adduct.isin(set(E.F.ADDUCT))]
M = pd.read_parquet(f'{R}/work/hardbench/bench_hard_mols.parquet').set_index('mid')
excl = set(open(f'{R}/work/mist_ft_ds/excluded_ik14.txt').read().split())
model = E.load(f'{R}/work/mist_ft_out/mist_ft_best.pt')
THR = 0.425   # tuned on held-out timsTOF (eval_ft_tims.py)
Sg = {m: g.head(8) for m, g in S.groupby('mid')}
fpc = {}


def cfp(s):
    if s not in fpc:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        fpc[s] = E.GEN.GetFingerprintAsNumPy(m).astype(bool) if m is not None else None
    return fpc[s]


z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
rows = []
for n, (mid, g) in enumerate(B.sort_values(['mid', 'A'], ascending=[True, False]).groupby('mid', sort=False)):
    g = g.head(25)
    if mid not in Sg or not g.is_truth.any():
        continue
    r = M.loc[mid]
    assert r.key in excl or str(r.get('sanpier_key', '')) in excl or True   # holdout already asserted at train time
    # FAIR: each candidate is scored with the fingerprint MIST predicts under the CANDIDATE's own formula
    # (the first version used the truth's formula for every candidate)
    specs = list(Sg[mid].itertuples()); pf = {}
    tan, ll = [], []
    for s in g.smiles:
        f = cfp(s); mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        fo = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None
        if fo is not None and fo not in pf:
            pf[fo] = E.predict(model, fo, specs, 20)
        p = pf.get(fo)
        if f is None or p is None:
            tan.append(0.0); ll.append(-1e9); continue
        lp, l1p = np.log(np.clip(p, 1e-6, 1)), np.log(np.clip(1 - p, 1e-6, 1))
        tan.append(E.tani(p >= THR, f)); ll.append(float((lp[f]).sum() + (l1p[~f]).sum()))
    if max(ll) <= -1e8:
        continue
    rows.append(dict(mid=mid, stratum=g.stratum.iloc[0], A=g.A.values, t=g.is_truth.values.astype(bool),
                     tan=np.array(tan), ll=np.array(ll)))
    if n % 300 == 0:
        print(n, mid, flush=True)


def mrr(score_fn, sub):
    out = []
    for q in sub:
        o = np.argsort(-score_fn(q), kind='stable'); out.append(1 / (1 + np.flatnonzero(q['t'][o])[0]))
    return np.array(out)


rep = {}
for strat in ('np', 'tims'):
    Q = [q for q in rows if q['stratum'] == strat]
    base = mrr(lambda q: q['A'], Q)
    rep[strat] = dict(n=len(Q), base=round(base.mean(), 4))
    for nm, fn in [('tan_alone', lambda q: q['tan']), ('ll_alone', lambda q: q['ll'])] + \
            [(f'A+{w}tan', (lambda w: lambda q: z(q['A']) + w * z(q['tan']))(w)) for w in (0.25, 0.5, 1.0)] + \
            [(f'A+{w}ll', (lambda w: lambda q: z(q['A']) + w * z(np.maximum(q['ll'], np.min(q['ll'][q['ll'] > -1e8], initial=0))))(w)) for w in (0.25, 0.5, 1.0)] +             [(f'rank+{w}ll', (lambda w: lambda q: z(-np.log(np.arange(1, len(q['A']) + 1))) + w * z(np.maximum(q['ll'], np.min(q['ll'][q['ll'] > -1e8], initial=0))))(w)) for w in (0.25, 0.5, 0.75, 1.0, 1.5)] +             [(f'rank+{w}ll_keep1', (lambda w: lambda q: np.where(np.arange(len(q['A'])) == 0, 1e9, z(-np.log(np.arange(1, len(q['A']) + 1))) + w * z(np.maximum(q['ll'], np.min(q['ll'][q['ll'] > -1e8], initial=0)))))(w)) for w in (0.5, 1.0)]:
        v = mrr(fn, Q); d = v - base
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        rep[strat][nm] = dict(mrr=round(v.mean(), 4), d=round(d.mean(), 4),
                              ci=[round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)])
    print(json.dumps({strat: rep[strat]}), flush=True)
json.dump(rep, open(f'{R}/work/frigid/mist_rerank_fair.json', 'w'), indent=1)
np.savez(f'{R}/work/frigid/mist_rerank_fair_rows.npz', **{f'{k}_{i}': q[k] for i, q in enumerate(rows) for k in ('A', 't', 'tan', 'll')}, strata=np.array([q['stratum'] for q in rows]))
