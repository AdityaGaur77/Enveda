"""RIGID rule (r1212 A): if a candidate at ranks 2..K is a near-tie with the leader (base >= base[0] - DELTA) and has at least
DROT fewer rotatable bonds, move the most rigid such candidate (fewest rot bonds, then best base) to rank 1.
Params are chosen on half A (md5(qk) % 2 == 0) only, then read on half B. Controls:
  jitter  = same fire count, random lists, random challenger in ranks 2..K (2000 draws);
  shuffle = same rule, but rot-bond counts permuted inside each list's top K (500 draws) -> is it the feature or the near-tie?
Out: research/r1212/a_rigid.json"""
import sys, json, hashlib, itertools, numpy as np
sys.path.insert(0, 'research/r1212')
from a_lists import load, rr, after
from rdkit import Chem, RDLogger; from rdkit.Chem import rdMolDescriptors as M; RDLogger.DisableLog('rdApp.*')
rng = np.random.default_rng(0)
D = load(0.25)
for d in D:
    rot = []
    for s in d['S']:
        m = Chem.MolFromSmiles(s); rot.append(M.CalcNumRotatableBonds(m) if m is not None else 99)
    d['rot'] = np.array(rot)
H = np.array([int(hashlib.md5(d['qk'].encode()).hexdigest(), 16) % 2 for d in D])

def pick(d, K, delta, drot, rot=None):
    rot = d['rot'] if rot is None else rot
    c = [j for j in range(1, min(K, len(d['L']))) if d['base'][j] >= d['base'][0] - delta and rot[j] <= rot[0] - drot]
    return min(c, key=lambda j: (rot[j], -d['base'][j])) if c else None

def run(K, delta, drot, idx):
    g, f = 0., 0; res = brk = 0
    for i in idx:
        j = pick(D[i], K, delta, drot)
        if j is None: continue
        f += 1; x = after(D[i], j) - rr(D[i]['t']); g += x; res += x > 0; brk += x < 0
    return dict(fires=f, rescue=int(res), brk=int(brk), gain=round(g, 2))

def jitter(K, nf, idx, draws=2000):
    pool = [i for i in idx if len(D[i]['L']) >= 2]; out = []
    for _ in range(draws):
        out.append(sum(after(D[i], int(rng.integers(1, min(K, len(D[i]['L']))))) - rr(D[i]['t']) for i in rng.choice(pool, nf, replace=False)))
    return round(float(np.mean(out)), 2), round(float(np.quantile(out, .95)), 2)

def shuffled(K, delta, drot, idx, draws=500):
    out = []
    for _ in range(draws):
        g = 0.
        for i in idx:
            d = D[i]; r = d['rot'].copy(); k = min(K, len(r)); r[:k] = rng.permutation(r[:k])
            j = pick(d, K, delta, drot, r)
            if j is not None: g += after(d, j) - rr(d['t'])
        out.append(g)
    return round(float(np.mean(out)), 2), round(float(np.quantile(out, .95)), 2)

A = np.flatnonzero(H == 0); B = np.flatnonzero(H == 1); ALL = np.arange(len(D))
grid = list(itertools.product((3, 5), (0.25, 0.5, 1.0), (1, 2, 3)))
fitA = {g: run(*g, A) for g in grid}
best = max(grid, key=lambda g: (fitA[g]['gain'], -fitA[g]['fires']))
out = dict(n_lists=len(D), truth_in_list=int(sum(d['t'] > 0 for d in D)), grid_on_A={str(g): v for g, v in fitA.items()}, chosen=best)
for name, idx in (('A_fit', A), ('B_test', B), ('all', ALL)):
    r = run(*best, idx); r['jitter_mean_p95'] = jitter(best[0], max(r['fires'], 1), idx); r['shuffle_mean_p95'] = shuffled(*best, idx)
    out[name] = r
for b in ('r5', 'r8'):
    out['all_' + b] = run(*best, [i for i in ALL if D[i]['bench'] == b])
# robustness: the same rule at every grid point on half B (no picking)
out['grid_on_B'] = {str(g): run(*g, B) for g in grid}
json.dump(out, open('research/r1212/a_rigid.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in out.items() if not k.startswith('grid')}, indent=1, default=str))
print('grid on B gains:', {k: v['gain'] for k, v in out['grid_on_B'].items()})
assert out['all']['fires'] == out['A_fit']['fires'] + out['B_test']['fires']
