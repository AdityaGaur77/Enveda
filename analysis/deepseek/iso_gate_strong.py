"""Gate emulation against a *strong* leader (pop+metfrag fused, top1 0.446), not the raw pop prior.

The deployed leader is the neural ensemble (LB top1 ~0.46); the best bench analogue is the fused pop+fragment
leader. Question: when the PURE fragment evidence disagrees with that leader, is the fragment pick more often
right than the leader?  dRR/move = 0.5 * (prec_new - prec_lead); positive only if physics beats the leader.
"""
import json
import os

import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(ROOT, 'work', 'isobench')
W = os.path.join(ROOT, 'analysis', 'deepseek', 'work')


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


mols = json.load(open(os.path.join(B, 'bench.json')))
MF = json.load(open(os.path.join(B, 'scores_metfrag.json')))
PR = json.load(open(os.path.join(W, 'iso_prop_scores.json')))
rows = []
for m in mols:
    if len(m['cands']) < 2:
        continue
    ti = next(k for k, c in enumerate(m['cands']) if c['truth'])
    pop = np.array([c['pop'] for c in m['cands']], float)
    pop = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)
    d = lambda dd: np.array([np.nan if dd.get(c['smiles']) is None else dd[c['smiles']] for c in m['cands']], float)
    mf = d(MF['metfrag'][m['mid']])
    nf = d(PR['nfrag'][m['mid']])
    rows.append(dict(mid=m['mid'], ti=ti, pop=pop, mf=mf, pr=d(PR['prop'][m['mid']]),
                     cap=mf / np.log1p(np.maximum(nf, 1.0))))

LEAD = {
    'pop': lambda r: r['pop'],
    'pop+metfrag': lambda r: z(r['pop']) + z(r['mf']),
    'pop+metfrag_cap': lambda r: z(r['pop']) + z(r['cap']),
}
PICK = {
    'metfrag': lambda r: r['mf'],
    'prop': lambda r: r['pr'],
    'metfrag_cap': lambda r: r['cap'],
}
print('gate: pure fragment pick replaces the leader when it wins by >= thr in z units')
for lname, lfn in LEAD.items():
    lead_acc = np.mean([np.nanargmax(lfn(r)) == r['ti'] for r in rows])
    print(f'\nleader {lname}: top-1 {lead_acc:.3f}')
    for pname, pfn in PICK.items():
        for thr in (0.5, 1.0, 1.5, 2.0):
            fires = win = lead_ok = 0
            for r in rows:
                L, P = np.asarray(lfn(r), float), z(pfn(r))
                lead, pick = int(np.nanargmax(L)), int(np.nanargmax(P))
                if pick == lead or P[pick] - P[lead] < thr:
                    continue
                fires += 1
                win += int(pick == r['ti'])
                lead_ok += int(lead == r['ti'])
            if not fires:
                continue
            print('  pick %-13s thr %.1f  fires %4d (%4.1f%%)  prec_new %.3f  prec_lead %.3f  '
                  'dRR/move %+.3f  dMRR %+.4f' % (pname, thr, fires, 100 * fires / len(rows),
                                                  win / fires, lead_ok / fires,
                                                  0.5 * (win - lead_ok) / fires,
                                                  0.5 * (win - lead_ok) / len(rows)))
