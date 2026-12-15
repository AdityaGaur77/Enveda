"""Local end-to-end test of isdb_cell.py (r1213), run from the repo root: python research/r1213/isdb_cell_test.py
Fakes the Kaggle session with the 195 leak-free bench lists (web1208): submission.csv = neural z-sum top 25, test.parquet = the
bench spectra, _C2_E160_STATE = the bench V10/V9/CP/V11 scores; the r2b helpers come from p531r2b cell 41 (exec'd, not run).
Checks: (1) rerun mode writes exactly the fired swaps and they score like the bench rule; (2) commit mode is a dry run that leaves
submission.csv byte-identical; (3) a missing pack in rerun leaves the file byte-identical."""
import json, os, pickle, shutil, sys, time, numpy as np, pandas as pd
ROOT = os.getcwd(); W = 'analysis/deepseek/work/'; TMP = os.environ.get('TEMP', '.') + '/isv_test'
shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP + '/comp'); os.makedirs(TMP + '/work')
R = pickle.load(open(W + 'web1208_np_scores.pkl', 'rb'))['rows']; SP = pd.read_parquet(W + 'web1208_np_spectra.parquet')
WT = dict(v10=.48, v9=.22, cp=.16, v11=.14)
def z(v):
    v = np.asarray(v, float); m = np.isfinite(v)
    if m.sum() < 2 or np.std(v[m]) == 0: return np.zeros(len(v))
    return np.where(m, (v - v[m].mean()) / v[m].std(), 0.0)
sub, truth, S = [], {}, {f'_{k}_out': {} for k in WT}
for x in R:
    if x['qk'] not in x['keys']: continue
    ks = [m for m in WT if np.isfinite(np.asarray(x[m], float)).any()]
    b = sum(WT[m] * z(x[m]) for m in ks) / sum(WT[m] for m in ks); o = np.argsort(-b, kind='stable')[:25]
    sm = [x['smiles'][i] for i in o]; sub.append((x['qk'], ';'.join(sm))); truth[x['qk']] = x['smiles'][x['keys'].index(x['qk'])]
    for m in WT:
        S[f'_{m}_out'][x['qk']] = {x['smiles'][i]: float(x[m][i]) for i in o if np.isfinite(x[m][i])}
S['_audit'] = dict(status='applied')
pd.DataFrame(sub, columns=['molecule_id', 'smiles']).to_csv(TMP + '/work/submission.csv', index=False)
SP.rename(columns={'key': 'molecule_id', 'mzs': 'ms2_mzs', 'its': 'ms2_normalized_intensities'}).to_parquet(TMP + '/comp/test.parquet')
nb = json.load(open('kaggle/p531r2b/casmi26-p531r2b.ipynb', encoding='utf8'))
c41 = ''.join(nb['cells'][41]['source']); assert 'def _c2_libmax' in c41
cell = open('research/r1213/isdb_cell.py', encoding='utf8').read()
def session(rerun, pack, cap=999):
    g = dict(__name__='isv_test', IS_RERUN=rerun, NB_T0=time.time(), COMP=TMP + '/comp', _C2_E160_STATE=S)
    exec(c41.replace("if __name__ != 'c2_test':", "if False:"), g)
    exec(cell, g); g['ISV_PACK'] = pack; g['ISV_CAP'] = cap
    return g['_isv_run'](work=TMP + '/work', g=g)
before = open(TMP + '/work/submission.csv', 'rb').read()
# (2) commit dry run
a = session(False, 'research/r1213/pack'); assert open(TMP + '/work/submission.csv', 'rb').read() == before
print('commit dry run: would fire', len(a.get('fired', [])), a.get('stats'))
# (3) missing pack in rerun -> unchanged
a = session(True, TMP + '/nopack'); assert open(TMP + '/work/submission.csv', 'rb').read() == before and a['changed'] == 0, a
print('missing pack rerun: unchanged, reason', a['reason'][:60])
# (1) real rerun (no cap) and score the swaps
a = session(True, 'research/r1213/pack')
after = pd.read_csv(TMP + '/work/submission.csv'); bef = pd.DataFrame(sub, columns=['molecule_id', 'smiles'])
def rr(lst, t):
    L = lst.split(';'); return 1 / (L.index(t) + 1) if t in L[:25] else 0.0
g = [rr(n, truth[m]) - rr(o, truth[m]) for m, o, n in zip(bef.molecule_id, bef.smiles, after.smiles) if o != n]
g = np.array(g); print(f'rerun: fires {len(g)} fix {(g > 0).sum()} hurt {(g < 0).sum()} gain {g.sum():+.2f} | stats {a["stats"]}')
cap15 = sorted(a['fired'], key=lambda e: -e['cos'])[:15]
g15 = [rr(';'.join([e['chal'], e['lead']]), truth[e['mid']]) - rr(e['lead'], truth[e['mid']]) for e in cap15]
print(f'cap 15 by cosine: fix {sum(x > 0 for x in g15)} hurt {sum(x < 0 for x in g15)} rank-1 net {sum(g15):+.2f}')
assert len(g) == a['changed'] > 0
json.dump(dict(fires=len(g), fix=int((g > 0).sum()), hurt=int((g < 0).sum()), gain=round(float(g.sum()), 2), stats=a['stats']),
          open('research/r1213/isdb_cell_test.json', 'w'), indent=1)
print('ALL CHECKS PASSED')
