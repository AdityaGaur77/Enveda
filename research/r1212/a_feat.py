"""What separates a missed truth (rank 2-25) from the wrong leader? Share of lists where truth > leader per feature."""
import sys, numpy as np; sys.path.insert(0, 'research/r1212')
from a_lists import load
from rdkit import Chem, RDLogger; from rdkit.Chem import Descriptors, rdMolDescriptors as M; RDLogger.DisableLog('rdApp.*')
for lam in (0.0, 0.25, 0.5):
    D = load(lam)
    T = [d for d in D if d['tin']]
    b = {k: sum(1 for d in T if (lambda t: (k == '1' and t == 1) or (k == '2-5' and 2 <= t <= 5) or (k == '6-25' and 6 <= t <= 25) or (k == '>25' and t == 0))(d['t'])) for k in ('1', '2-5', '6-25', '>25')}
    print(f'lam {lam}: lists {len(D)} truth-in-sample {len(T)} buckets {b} MRR(in-sample) {np.mean([1/d["t"] if d["t"] else 0 for d in T]):.3f}')
D = load(0.25); M2 = [d for d in D if d['t'] >= 2]
def desc(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return {}
    return dict(stereo=len(Chem.FindMolChiralCenters(m, includeUnassigned=True)), rings=M.CalcNumRings(m), arom=M.CalcNumAromaticRings(m),
                fsp3=M.CalcFractionCSP3(m), hbd=M.CalcNumHBD(m), logp=Descriptors.MolLogP(m), rotb=M.CalcNumRotatableBonds(m),
                me=s.count('OC)') + s.count('(OC') + s.upper().count('COC'), charge=sum(abs(a.GetFormalCharge()) for a in m.GetAtoms()))
print('missed lists (truth rank 2-25):', len(M2))
feat = {}
for d in M2:
    t = d['t'] - 1
    for k in ['nn', 'pop', 'san'] + list(d['Z']):
        v = d[k] if k in ('nn', 'pop', 'san') else d['Z'][k]
        feat.setdefault(k, []).append(np.sign(v[t] - v[0]))
    a, c = desc(d['S'][t]), desc(d['S'][0])
    for k in a:
        if k in c: feat.setdefault('d_' + k, []).append(np.sign(a[k] - c[k]))
for k, v in feat.items():
    v = np.array(v); print(f'{k:8s} n {len(v):3d} truth>leader {np.mean(v>0):.2f} truth<leader {np.mean(v<0):.2f}')
