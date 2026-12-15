import json, math, os, hashlib, sys
import numpy as np, pandas as pd
from pathlib import Path

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R / "analysis/deepseek/work"

def mrr25(rank):
    # rank is 1-based or None
    if rank is None or rank > 25: return 0.0
    return 1.0 / rank

def rank_of(key, keys, scores, higher_is_better=True):
    # keys/scores are lists; find key's rank (1-based). tie-averaged MRR handled outside? 
    # We'll use deterministic ordering: score desc, key asc for ties.
    if key not in set(keys):
        return None
    arr = []
    for k,s in zip(keys, scores):
        if s is None or (isinstance(s,float) and (np.isnan(s) or np.isinf(s))):
            sv = -1e30 if higher_is_better else 1e30
        else:
            sv = float(s)
        arr.append((k, sv))
    # sort
    arr.sort(key=lambda x: (-x[1], x[0]) if higher_is_better else (x[1], x[0]))
    # find rank (1-based). For ties in score, use average rank among tied group for reporting? 
    # But easier to use first position; tie-averaged MRR is the control target.
    # We'll compute both: ordinal rank and tie-averaged reciprocal rank.
    pos = None
    for i,(k,sv) in enumerate(arr):
        if k == key:
            pos = i
            break
    if pos is None: return None
    return pos + 1

def tie_avg_mrr25(key, keys, scores, higher_is_better=True):
    if key not in set(keys):
        return 0.0
    arr = []
    for k,s in zip(keys, scores):
        if s is None or (isinstance(s,float) and (np.isnan(s) or np.isinf(s))):
            sv = -1e30 if higher_is_better else 1e30
        else:
            sv = float(s)
        arr.append((k, sv))
    # group by score
    # rank ranges
    arr_sorted = sorted(arr, key=lambda x: -x[1] if higher_is_better else x[1])
    i = 0
    while i < len(arr_sorted):
        j = i
        while j < len(arr_sorted) and arr_sorted[j][1] == arr_sorted[i][1]:
            j += 1
        # ranks i+1 .. j are tied
        ks = [k for k,_ in arr_sorted[i:j]]
        if key in ks:
            # average 1/r over ranks i+1..j
            rr = [1.0/r if r<=25 else 0.0 for r in range(i+1, j+1)]
            return float(np.mean(rr))
        i = j
    return 0.0

def zscore(xs):
    a = np.array(xs, dtype=float)
    m = np.nanmean(a)
    s = np.nanstd(a)
    if not np.isfinite(s) or s == 0:
        return np.zeros_like(a)
    return (a - m) / s

def bootstrap_ci(values, fn=np.mean, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.array(values, dtype=float)
    if len(v) == 0: return [None,None]
    bs = []
    for _ in range(n):
        samp = rng.choice(v, size=len(v), replace=True)
        bs.append(fn(samp))
    lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
    return [float(lo), float(hi)]

def _is_missing(r):
    return r is None or (isinstance(r, float) and np.isnan(r))

def summarize(ranks, n_total, label):
    # ranks: list of 1-based rank or None/NaN (not in scored prefix / not present)
    present = [float(r) for r in ranks if not _is_missing(r)]
    n=len(ranks); npres=len(present)
    def rate(k):
        return sum(1 for r in present if r <= k) / npres if npres else 0.0
    def rate_all(k):
        return sum(1 for r in present if r <= k) / n if n else 0.0
    mrr = float(np.mean([mrr25(r) for r in present])) if npres else 0.0
    mrr_all = float(np.mean([mrr25(r) for r in ranks])) if n else 0.0
    med = float(np.median(present)) if present else None
    return dict(label=label, n=n, n_present=npres, presence=npres/n if n else 0,
                top1=rate(1), top5=rate(5), top25=rate(25),
                top1_all=rate_all(1), top5_all=rate_all(5), top25_all=rate_all(25),
                median=med, mrr25_present=mrr, mrr25_all=mrr_all)

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--scores', default='r8_tims_scores_300.pkl')
    ap.add_argument('--q', default='r8_tims_queries.parquet')
    ap.add_argument('--pools', default='r5_pool_stats_tims.json')
    ap.add_argument('--out', default='r8_tims_analysis.json')
    a=ap.parse_args()

    q=pd.read_parquet(WORK/a.q)
    scores=pd.read_pickle(WORK/a.scores)
    rows=scores['rows']
    byq={r['qk']:r for r in rows}
    pool_stats=json.load(open(WORK/a.pools)) if (WORK/a.pools).exists() else None
    # map pool size
    pool_full={}
    if pool_stats:
        for k,f,c,t in zip(pool_stats['qk'],pool_stats['full'],pool_stats['capped'],pool_stats['truth_in']):
            pool_full[k]=dict(full=f,capped=c,truth_in=t)

    # build per-query records
    per=[]
    for qr in q.itertuples(index=False):
        qk=str(qr.key)
        rec=dict(qk=qk, formula=qr.formula, held_reason=qr.held_reason,
                 ingest_libs=qr.ingest_libs, in_coconut=bool(qr.in_coconut), n_spectra=int(qr.n_spectra))
        ps=pool_full.get(qk)
        if ps: rec.update(ps)
        r=byq.get(qk)
        if r is None:
            rec['scored']=False; per.append(rec); continue
        rec['scored']=True
        keys=list(r['keys']); smiles=list(r['smiles'])
        rec['n_scored']=len(keys)
        rec['truth_in_scored']=qk in set(keys)
        def get(name):
            v=r.get(name)
            if v is None: return [np.nan]*len(keys)
            return list(v)
        cp=get('cp'); v11=get('v11'); san=get('san')
        # z(CP)+z(V11)
        zcp=zscore(cp); zv11=zscore(v11)
        fused=(zcp+zv11).tolist()
        rec['rank_cp']=rank_of(qk, keys, cp)
        rec['rank_v11']=rank_of(qk, keys, v11)
        rec['rank_san']=rank_of(qk, keys, san)
        rec['rank_fused']=rank_of(qk, keys, fused)
        # also store scores? no, keep small
        # random-order control rank (analytic/empirical): expected uniform
        per.append(rec)

    perdf=pd.DataFrame(per)
    scored=perdf[perdf['scored']==True].copy()
    print('scored',len(scored),'/',len(perdf))
    print('truth in scored', scored['truth_in_scored'].sum())

    arms={}
    for arm in ['cp','v11','fused','san']:
        col='rank_'+arm
        ranks=scored[col].tolist()  # None if not present
        s=summarize(ranks, len(scored), arm)
        # bootstrap CI over queries (resample queries)
        present_mask=[r is not None for r in ranks]
        # top25_all bootstrap
        top25_vals=[1.0 if (r is not None and r<=25) else 0.0 for r in ranks]
        mrr_vals=[mrr25(r) for r in ranks]
        s['top25_all_ci']=bootstrap_ci(top25_vals)
        s['mrr25_all_ci']=bootstrap_ci(mrr_vals)
        # on present only
        if any(present_mask):
            p_ranks=[r for r in ranks if r is not None]
            s['top25_present_ci']=bootstrap_ci([1.0 if r<=25 else 0.0 for r in p_ranks])
            s['mrr25_present_ci']=bootstrap_ci([mrr25(r) for r in p_ranks])
            s['median_ci']=bootstrap_ci(p_ranks, fn=np.median)
        # random-order control: for each query, P(rank<=k)=min(k,n)/n
        rand_top25=[]; rand_mrr=[]
        for _,row in scored.iterrows():
            n=row['n_scored'] if pd.notna(row.get('n_scored')) else 0
            if n<=0: 
                rand_top25.append(0.0); rand_mrr.append(0.0); continue
            k=25
            rand_top25.append(min(k,n)/n)
            # expected MRR@25 under random permutation
            m=min(k,n)
            rand_mrr.append((sum(1.0/r for r in range(1,m+1)))/n)
        s['random_top25_all']=float(np.mean(rand_top25))
        s['random_mrr25_all']=float(np.mean(rand_mrr))
        # paired delta vs san
        if arm!='san':
            d25=[]; dm=[]
            san_ranks=scored['rank_san'].tolist()
            for r,sr in zip(ranks,san_ranks):
                a25=1.0 if (r is not None and r<=25) else 0.0
                b25=1.0 if (sr is not None and sr<=25) else 0.0
                d25.append(a25-b25); dm.append(mrr25(r)-mrr25(sr))
            s['delta_top25_vs_san']=float(np.mean(d25))
            s['delta_top25_vs_san_ci']=bootstrap_ci(d25)
            s['delta_mrr25_vs_san']=float(np.mean(dm))
            s['delta_mrr25_vs_san_ci']=bootstrap_ci(dm)
        arms[arm]=s
        print(arm, 'n_present',s['n_present'],'top25_present',round(s['top25'],3),'median',s['median'],'mrr25_present',round(s['mrr25_present'],3))

    # by pool size bucket
    buckets=[(0,50,'<=50'),(51,100,'51-100'),(101,200,'101-200'),(201,300,'201-300'),(301,10**9,'>300')]
    by_bucket={}
    for lo,hi,name in buckets:
        sub=scored[(scored['n_scored']>=lo)&(scored['n_scored']<=hi)]
        if len(sub)==0: continue
        by_bucket[name]={'n':len(sub)}
        for arm in ['cp','v11','fused','san']:
            ranks=sub['rank_'+arm].tolist()
            by_bucket[name][arm]=summarize(ranks,len(sub),arm)
    # jitter control for fused arm: lambda grid on z(CP)+lambda*z(V11), fit/test split by md5
    # fit-select lambda on fit half, evaluate on test half. Then random-jitter control.
    lambdas=[0.0,0.25,0.5,0.75,1.0,1.25,1.5,2.0,3.0]
    def fused_score(cp,v11,lam):
        zc=zscore(cp); zv=zscore(v11); return (zc+lam*zv).tolist()
    # split
    fit_idx=[]; test_idx=[]
    for i,row in scored.reset_index(drop=True).iterrows():
        h=int(hashlib.md5(row['qk'].encode()).hexdigest()[0],16)
        (fit_idx if h<8 else test_idx).append(i)
    scored_r=scored.reset_index(drop=True)
    def eval_lam(lam, idxs, noise_sd=0.0, rng=None):
        vals=[]
        for i in idxs:
            rowq=scored_r.iloc[i]; qk=rowq['qk']; r=byq[qk]
            keys=list(r['keys']); cp=list(r.get('cp') or [np.nan]*len(keys)); v11=list(r.get('v11') or [np.nan]*len(keys))
            sc=fused_score(cp,v11,lam)
            if noise_sd>0 and rng is not None:
                sc=(np.array(sc)+rng.normal(0,noise_sd,size=len(sc))).tolist()
            vals.append(mrr25(rank_of(qk, keys, sc)))
        return float(np.mean(vals)) if vals else 0.0
    # fit-select lambda
    lam_fit=[(lam, eval_lam(lam, fit_idx)) for lam in lambdas]
    best_lam=max(lam_fit, key=lambda x:x[1])[0]
    test_mrr=eval_lam(best_lam, test_idx)
    fit_mrr=eval_lam(best_lam, fit_idx)
    # random-jitter control: add gaussian noise to scores (sd matched to score sd) and pick best lambda on fit
    rng=np.random.default_rng(20261208)
    jitter_draws=[]
    for draw in range(200):
        # noise sd = small relative; use 0.1 * pooled sd of fused scores
        noise_sd=0.1
        # fit-select under jitter
        lam_fit_j=[(lam, eval_lam(lam, fit_idx, noise_sd=noise_sd, rng=rng)) for lam in lambdas]
        bl=max(lam_fit_j, key=lambda x:x[1])[0]
        jitter_draws.append(eval_lam(bl, test_idx, noise_sd=noise_sd, rng=rng))
    jitter_ctrl=dict(best_lam=best_lam, fit_mrr25=fit_mrr, test_mrr25=test_mrr,
                     n_fit=len(fit_idx), n_test=len(test_idx),
                     jitter_mean=float(np.mean(jitter_draws)), jitter_std=float(np.std(jitter_draws)),
                     jitter_p95=float(np.percentile(jitter_draws,95)),
                     jitter_max=float(np.max(jitter_draws)), n_draws=len(jitter_draws),
                     beats_jitter_mean=test_mrr > float(np.mean(jitter_draws)),
                     beats_jitter_p95=test_mrr > float(np.percentile(jitter_draws,95)))
    print('jitter ctrl', jitter_ctrl)

    out=dict(meta=dict(scores=a.scores, n_scored=len(scored), n_queries=len(perdf),
                       truth_in_scored=int(scored['truth_in_scored'].sum())),
             arms=arms, by_bucket=by_bucket, jitter_control=jitter_ctrl,
             per_query=per)
    json.dump(out, open(WORK/a.out,'w'), indent=2)
    print('saved', WORK/a.out)

if __name__=='__main__':
    main()
