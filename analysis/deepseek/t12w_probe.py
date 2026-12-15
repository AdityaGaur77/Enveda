import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
W = Path('analysis/deepseek/work')
clean = pd.read_parquet(W / 'r5_clean150.parquet')
hold = set(Path('research/r1213/ft/hold_keys.txt').read_text().split())
qks = sorted(set(clean.key.astype(str)) & hold)
rows = {str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_300.pkl','rb'))['rows'] if str(r['qk']) in qks}
rows.update({str(r['qk']): r for r in pickle.load(open(W / 'r5_scores_1000.pkl','rb'))['rows'] if str(r['qk']) in qks})
pop_df = pd.read_parquet(W / 'r5_pool_cands2_all.parquet', columns=['qk', 'skey', 'pop'])
pop_df = pop_df[pop_df.qk.astype(str).isin(qks)]
pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df['pop'])}
inp = {e['mid']: e['cands'] for e in json.loads((W/'brsig_gl_in_r5.json').read_text())}
inp.update({e['mid']: e['cands'] for e in json.loads((W/'brsig_gl_in_r5x.json').read_text())})
def z(v):
    v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v)
    return (v-m)/s if s > 0 else np.zeros(len(v))
res = {}
for name in ('san', 'nn', 'nnpop', 'pop'):
    ov = []
    for k in qks:
        r = rows[k]
        if name == 'san':
            b = z(r['san'])
        else:
            nn = sum(np.array([.48,.22,.16,.14])[i]*z(r[m]) for i,m in enumerate(('v10','v9','cp','v11')))
            if name == 'nn': b = nn
            else:
                pv = np.array([pop.get((k, str(kk)), np.nan) for kk in r['keys']], float)
                pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
                b = nn + 0.25*z(pv) if name == 'nnpop' else z(pv)
        L = [str(r['smiles'][i]) for i in np.argsort(-b, kind='stable')[:25]]
        ov.append(len(set(L) & set(inp.get(k, []))) / len(L))
    res[name] = float(np.mean(ov))
print(res)
