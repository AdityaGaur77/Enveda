"""Second test, on the stratum that matters: timsTOF class-3 truths.

897 of the 4,243 pool-absent public-train structures are timsTOF measurements (the instrument family of
the hidden test). No specialty store holds them (LOTUS 0, MassBank 0, MEGx 0, Selleck 0, extlibA 0,
extlib2 3), but 796/897 are inside the 105.9 M PubChem tier. So the only remaining presence route for
that stratum is PubChem itself; the question is whether the truth survives the channel's budget.

Test: for each sampled timsTOF class-3 truth, take the same-mass PubChem window (+/-10 ppm) restricted
to the top-60 by documentation popularity (the channel's prior), add the truth, and rank with
  (a) popularity alone (what the doc prior sees), (b) the untrained MetFrag-lite frag_rescore.
Report Mrr@25 / top-1 for both. Untrained scorer, no truth inserted by hand beyond its own key.

  python -3.14 -X utf8 analysis/deepseek/big_presence_test2.py -> work/big_presence_test2.json
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
from multiprocessing import Pool

ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
PC = os.path.join(ROOT, 'ext', 'ahmedberatozer__casmi26-pubchem-tier')
POP = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-pubchem-popularity-prior')
FRAG = os.path.join(ROOT, 'analysis', 'hardbench', 'vendor', 'frag_rescore.py')
PPM = 10.0
_W, _F = {}, {}


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0, os.path.dirname(FRAG))
    import frag_rescore as m
    _F['m'] = m
    _W['mass'] = np.load(os.path.join(PC, 'pc_mass.npy'), mmap_mode='r')
    _W['off'] = np.load(os.path.join(PC, 'pc_off.npy'), mmap_mode='r')
    _W['smi'] = np.load(os.path.join(PC, 'pc_smiles.npy'), mmap_mode='r')
    _W['ik'] = np.load(os.path.join(POP, 'pc_ik14.npy'), mmap_mode='r')
    _W['ls'] = np.load(os.path.join(POP, 'pc_lsid.npy'), mmap_mode='r')
    _W['lp'] = np.load(os.path.join(POP, 'pc_lpmid.npy'), mmap_mode='r')


def _ik(x):
    return x.decode('ascii', 'ignore') if isinstance(x, (bytes, np.bytes_)) else str(x)


def job(item):
    key, mass, spectra = item
    m_, off, smi = _W['mass'], _W['off'], _W['smi']
    lo = int(np.searchsorted(m_, mass * (1 - PPM / 1e6), 'left'))
    hi = int(np.searchsorted(m_, mass * (1 + PPM / 1e6), 'right'))
    if hi <= lo:
        return None
    pop = np.log1p(np.asarray(_W['ls'][lo:hi], np.float32)) + np.log1p(np.asarray(_W['lp'][lo:hi], np.float32))
    order = np.argsort(-pop, kind='stable')
    keys, smis, best = [], [], {}
    for i in order:                                   # distinct keys, highest-popularity row wins
        k = _ik(_W['ik'][lo + i])
        if not k or k in best:
            continue
        best[k] = True
        keys.append(k)
        smis.append(bytes(smi[off[lo + i]:off[lo + i + 1]]).decode('ascii', 'ignore'))
    if key not in best:
        return dict(key=key, ok=False, n=len(keys), rank_pop=None)
    rank_pop = keys.index(key) + 1
    if rank_pop > 60:
        return dict(key=key, ok=False, n=len(keys), rank_pop=rank_pop)
    k60, s60 = keys[:60], smis[:60]
    sc = _F['m'].score_molecule(spectra, s60, cfg=None, cache={})
    s = np.array([np.nan if v is None else v for v in sc], float)
    s = np.nan_to_num(s, nan=-1e9)
    ti = k60.index(key)
    return dict(key=key, ok=True, n=len(k60), rank_pop=rank_pop,
                rank_frag=1 + int((s > s[ti]).sum() + (s[np.arange(len(s)) != ti] == s[ti]).sum()))


def main():
    t0 = time.time()
    c3 = pd.read_parquet(os.path.join(OUT, 'big_presence_class3_pool.parquet'))
    c3['key'] = c3.key.astype(str)
    tim = c3[c3.inst.astype(str).str.contains('tims', case=False) & c3.pc]
    print('timsTOF class3 in PubChem tier', len(tim), flush=True)
    rng = np.random.default_rng(0)
    n = min(250, len(tim))
    tim = tim.iloc[rng.choice(len(tim), n, replace=False)]
    cols = ['inchikey14', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    tr = pd.read_parquet(os.path.join(ROOT, 'data', 'train.parquet'), columns=cols,
                         filters=[('inchikey14', 'in', tim.key.tolist())])
    sp = {}
    for r in tr.itertuples():
        k = str(r.inchikey14)
        sp.setdefault(k, []).append(dict(mz=np.asarray(r.ms2_mzs, float),
                                         it=np.asarray(r.ms2_normalized_intensities, float),
                                         adduct=r.adduct, prec=float(r.precursor_mz),
                                         mode=1 if r.ionization_mode == 'positive' else -1))
    jobs = [(k, float(m), sp[k][:2]) for k, m in zip(tim.key, tim.mass) if k in sp]
    print('jobs', len(jobs), f'{time.time()-t0:.0f}s', flush=True)
    with Pool(8, initializer=_init) as P:
        res = [r for r in P.map(job, jobs, chunksize=4) if r]
    d = pd.DataFrame([r for r in res if r['ok']])
    okall = pd.DataFrame(res)
    out = dict(n_tims_pc=len(tim), n_jobs=len(jobs), n_ok=len(d),
               frac_truth_in_top60=float(len(d) / max(1, len(okall))),
               median_n=float(d.n.median()) if len(d) else None,
               frag_top1=float((d.rank_frag == 1).mean()) if len(d) else None,
               frag_top5=float((d.rank_frag <= 5).mean()) if len(d) else None,
               frag_top25=float((d.rank_frag <= 25).mean()) if len(d) else None,
               frag_mrr=float((1 / d.rank_frag).mean()) if len(d) else None,
               pop_rank_median=float(okall.rank_pop.median()) if 'rank_pop' in okall else None,
               pop_top60=float((okall.rank_pop <= 60).mean()) if 'rank_pop' in okall else None,
               pop_mrr_top60=float((1 / d.rank_pop).mean()) if len(d) else None,
               pop_mrr_all=float((1 / okall.rank_pop.clip(upper=1e6)).sum() / max(1, len(okall))))
    print(out, flush=True)
    json.dump(dict(summary=out, rows=d.to_dict('records')),
              open(os.path.join(OUT, 'big_presence_test2.json'), 'w'), indent=2)
    print('done', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
