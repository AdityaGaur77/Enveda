"""ISDB-LOTUS (CFM-ID 4 in-silico spectra) as a scorer on 209 leak-free timsTOF NP queries (enveda-np-examples)
with their full COCONUT same-formula pools (research/web1208, web1208_np_scores.pkl).
Usage: python analysis/deepseek/an_isdb.py   -> work/an_isdb.json
Step 1 parses the two MGFs into work/isdb_lotus.pkl (IK14 -> {pos, neg} peaks), cached."""
import os, pickle, json, numpy as np, pandas as pd

W = 'analysis/deepseek/work/'
CACHE = W + 'isdb_lotus.pkl'

def parse(path):
    out, ik, pk = {}, None, []
    with open(path, encoding='utf8', errors='ignore') as f:
        for line in f:
            if line.startswith('INCHIKEY='): ik = line[9:23]
            elif line.startswith('END IONS'):
                if ik and pk: out[ik] = np.array(pk, float)
                ik, pk = None, []
            elif line[:1].isdigit():
                a = line.split()
                if len(a) >= 2: pk.append((float(a[0]), float(a[1])))
    return out

if os.path.exists(CACHE):
    DB = pickle.load(open(CACHE, 'rb'))
else:
    DB = {'pos': parse('data/isdb/isdb_lotus_pos_energySum.mgf'), 'neg': parse('data/isdb/isdb_lotus_neg_energySum.mgf')}
    if os.environ.get('ISDB_FINAL'): pickle.dump(DB, open(CACHE, 'wb'))
print('ISDB structures pos', len(DB['pos']), 'neg', len(DB['neg']))

def cos(qm, qi, ref, prec, tol=0.01):
    """greedy matched cosine on sqrt intensities, fragments below precursor - 0.5 only."""
    keep = qm < prec - 0.5; qm, qi = qm[keep], np.sqrt(qi[keep])
    r = ref[ref[:, 0] < prec - 0.5]
    if len(qm) == 0 or len(r) == 0: return 0.0
    rm, ri = r[:, 0], np.sqrt(r[:, 1])
    d = np.abs(qm[:, None] - rm[None, :]); pairs = np.argwhere(d <= tol)
    if len(pairs) == 0: return 0.0
    sc = qi[pairs[:, 0]] * ri[pairs[:, 1]]; used_q, used_r, s = set(), set(), 0.0
    for k in np.argsort(-sc):
        a, b = pairs[k]
        if a in used_q or b in used_r: continue
        used_q.add(a); used_r.add(b); s += sc[k]
    return s / (np.linalg.norm(qi) * np.linalg.norm(ri))

R = pickle.load(open(W + 'web1208_np_scores.pkl', 'rb'))['rows']
SP = pd.read_parquet(W + 'web1208_np_spectra.parquet')
SPg = {k: g for k, g in SP.groupby('key')}

def z(v):
    v = np.asarray(v, float); m = np.isfinite(v)
    v = np.where(m, v, np.nanmean(v) if m.any() else 0.0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

rows = []
for x in R:
    k = np.array(x['keys'])
    if x['qk'] not in k or x['qk'] not in SPg: continue
    g = SPg[x['qk']]; isd = []
    for c in k:
        best = np.nan
        for _, s in g.iterrows():
            ref = DB['pos' if s.pol == 'positive' else 'neg'].get(c)
            if ref is None: continue
            v = cos(np.asarray(s.mzs, float), np.asarray(s.its, float), ref, float(s.precursor_mz))
            best = v if not np.isfinite(best) else max(best, v)
        isd.append(best)
    x = dict(x, isdb=isd); x['t'] = int(np.where(k == x['qk'])[0][0]); rows.append(x)

def rank(s, t): return 1 + (s > s[t]).sum() + 0.5 * ((s == s[t]).sum() - 1)
rng = np.random.default_rng(0)
def shuf(v):
    v = np.asarray(v, float).copy(); m = np.isfinite(v); v[m] = rng.permutation(v[m]); return v
arms = {'v10': lambda x: z(x['v10']), 'e160w': lambda x: 0.48*z(x['cp'])+0.22*z(x['v11'])+0.16*z(x['v10'])+0.14*z(x['v9']),
        'isdb': lambda x: z(x['isdb'])}
for w in (0.25, 0.5, 1.0):
    arms[f'v10+{w}isdb'] = (lambda w: lambda x: z(x['v10']) + w * z(x['isdb']))(w)
    arms[f'v10+{w}shuf'] = (lambda w: lambda x: z(x['v10']) + w * z(shuf(x['isdb'])))(w)
res = {'n': len(rows), 'truth_cov': float(np.mean([np.isfinite(x['isdb'][x['t']]) for x in rows])),
       'cand_cov': float(np.mean([np.isfinite(np.asarray(x['isdb'], float)).mean() for x in rows]))}
for a, f in arms.items():
    r = np.array([rank(f(x), x['t']) for x in rows]); rr = np.where(r <= 25, 1 / r, 0)
    res[a] = dict(top1=float(np.mean(r <= 1)), mrr=float(rr.mean()))
# subset where the truth has an ISDB spectrum (the only place it can help)
cov = [x for x in rows if np.isfinite(x['isdb'][x['t']])]
for a in ('v10', 'isdb', 'v10+0.5isdb', 'v10+0.5shuf'):
    r = np.array([rank(arms[a](x), x['t']) for x in cov]); res['cov_' + a] = dict(n=len(cov), top1=float(np.mean(r <= 1)), mrr=float(np.where(r <= 25, 1 / r, 0).mean()))

# control A: membership only (is the candidate in ISDB/LOTUS at all?) = a popularity-type prior
memb = lambda x: np.isfinite(np.asarray(x['isdb'], float)).astype(float)
for w in (0.25, 0.5):
    r = np.array([rank(z(x['v10']) + w * z(memb(x)), x['t']) for x in rows]); res[f'v10+{w}memb'] = dict(top1=float(np.mean(r <= 1)), mrr=float(np.where(r <= 25, 1 / r, 0).mean()))
# control B: pools cut to ISDB-covered candidates only (pure spectrum effect, no coverage asymmetry)
for a in ('v10', 'v10+0.25isdb', 'v10+0.25shuf'):
    r = []
    for x in cov:
        m = np.isfinite(np.asarray(x['isdb'], float)); y = {k: list(np.asarray(x[k], object)[m]) if isinstance(x[k], list) else x[k] for k in x}
        t = int(np.where(np.array(y['keys']) == x['qk'])[0][0]); r.append(rank(arms[a](y), t))
    r = np.array(r); res['covpool_' + a] = dict(n=len(r), top1=float(np.mean(r <= 1)), mrr=float(np.where(r <= 25, 1 / r, 0).mean()))
# top-25 rank-1 vote: does ISDB fix a wrong V10/e160 leader inside the scorer's own top 5 (same formula)?
for base in ('v10', 'e160w'):
    fix = hurt = fired = 0
    for x in rows:
        b = arms[base](x); o = np.argsort(-b)[:5]; isd = np.asarray(x['isdb'], float)[o]
        if not np.isfinite(isd).any(): continue
        j = o[int(np.nanargmax(isd))]
        if j == o[0] or not np.isfinite(isd[0]) or np.nanmax(isd) < isd[0] + 0.10: continue
        fired += 1; fix += j == x['t']; hurt += o[0] == x['t']
    res['vote_' + base] = dict(fired=fired, fixed=int(fix), hurt=int(hurt))
print(json.dumps(res, indent=1)); json.dump(res, open(W + 'an_isdb.json', 'w'), indent=1)
