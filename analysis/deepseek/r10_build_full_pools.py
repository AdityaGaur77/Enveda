"""Build UNCAPPED (except DP_WIN_CAP=20000 md5 window cap) same-formula pools for R10.
Follows deep_cell.py: +-2ppm, formula check, md5(mid+ik) window cap 20000.
Uses pc_mass/off/smiles from an_time_e2e/input and pc_ik14 from POP.
"""
import argparse, json, hashlib, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R/"analysis/deepseek/work"
PC = R/"analysis/deepseek/work/an_time_e2e/input"
POP = R/"ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
PPM = 2.0
WIN_CAP = 20000
_W = {}

def _init():
    sys.path.insert(0, str(R/"ext/ahmedberatozer__casmi26-v4b-models/code"))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    _W['Chem']=Chem; _W['md']=rdMolDescriptors
    _W['mass']=np.load(PC/'pc_mass.npy', mmap_mode='r')
    _W['off']=np.load(PC/'pc_off.npy', mmap_mode='r')
    _W['buf']=np.load(PC/'pc_smiles.npy', mmap_mode='r')
    _W['ik']=np.load(POP/'pc_ik14.npy', mmap_mode='r')

def job(task):
    qk, qsmi, qformula, qmass = task
    t0=time.time(); Chem,md=_W['Chem'],_W['md']
    mass,off,buf,ik=_W['mass'],_W['off'],_W['buf'],_W['ik']
    tol=float(qmass)*PPM*1e-6
    lo=int(np.searchsorted(mass, float(qmass)-tol, 'left'))
    hi=int(np.searchsorted(mass, float(qmass)+tol, 'right'))
    if hi<=lo:
        return dict(qk=qk,n_win=0,n_formula=0,truth_in=False,keys=[],smiles=[],secs=round(time.time()-t0,2))
    o=np.asarray(off[lo:hi+1], np.int64)
    raw=bytes(buf[o[0]:o[-1]]); b=o[0]
    win=[(ik[lo+i].decode('ascii','ignore') if isinstance(ik[lo+i],bytes) else str(ik[lo+i]),
          raw[o[i]-b:o[i+1]-b].decode('ascii','ignore')) for i in range(hi-lo)]
    n_win=len(win)
    if len(win)>WIN_CAP:
        win=sorted(win, key=lambda kv: hashlib.md5((qk+kv[0]).encode()).hexdigest())[:WIN_CAP]
    seen=set(); keys=[]; smis=[]
    for k,s in win:
        if k in seen: continue
        m=Chem.MolFromSmiles(s)
        if m is None or md.CalcMolFormula(m)!=qformula: continue
        seen.add(k); keys.append(k); smis.append(s)
    return dict(qk=qk,n_win=n_win,n_win_capped=len(win),n_formula=len(keys),
                truth_in=qk in seen, keys=keys, smiles=smis, secs=round(time.time()-t0,2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--q', default='r8_tims_queries.parquet')
    ap.add_argument('--tag', default='_full')
    ap.add_argument('--workers', type=int, default=2)
    a=ap.parse_args()
    q=pd.read_parquet(WORK/a.q)
    tasks=[(str(r.key), str(r.smiles), str(r.formula), float(r.exact_mass)) for r in q.itertuples(index=False)]
    print('full pools for',len(tasks),'queries workers',a.workers,'ppm',PPM,'win_cap',WIN_CAP,flush=True)
    t0=time.time()
    with Pool(a.workers, initializer=_init) as P:
        res=P.map(job, tasks, chunksize=1)
    print('time',round(time.time()-t0,1),'s')
    print('truth_in',sum(r['truth_in'] for r in res),'/',len(res))
    sizes=[r['n_formula'] for r in res]
    print('formula-pool sizes median',np.median(sizes),'p10',np.percentile(sizes,10),'p90',np.percentile(sizes,90),'min',min(sizes),'max',max(sizes))
    json.dump({k:[r[k] for r in res] for k in ('qk','n_win','n_win_capped','n_formula','truth_in','secs')},
              open(WORK/(f'r10_pool_stats{a.tag}.json'),'w'))
    rows=[]
    for r in res:
        for k,s in zip(r['keys'],r['smiles']): rows.append((r['qk'],k,s))
    df=pd.DataFrame(rows, columns=['qk','ck','smiles'])
    df.to_parquet(WORK/(f'r10_pool_cands{a.tag}.parquet'), index=False)
    print('cands',len(df),'saved')

if __name__=='__main__':
    main()
