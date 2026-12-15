import numpy as np, pandas as pd, pyarrow.parquet as pq, sys, collections, random
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
rng = np.random.default_rng(7)

ROOT = r"C:\Users\adity\Downloads\Enveda\data"
f = pq.ParquetFile(ROOT + r"\train.parquet")
frames = []
for rg in range(3):  # enveda-180 only, ~393k rows
    t = f.read_row_group(rg, columns=["ingest_lib", "inchikey14", "adduct", "precursor_mz",
                                      "ms2_mzs", "ms2_normalized_intensities",
                                      "collision_energy_orig", "collision_energy_ev"]).to_pandas()
    frames.append(t[t.ingest_lib == "enveda-180"])
df = pd.concat(frames, ignore_index=True)
print("enveda-180 rows:", len(df))

def prep(mzs, its, top=120):
    mz = np.asarray(mzs, float); it = np.asarray(its, float)
    n = min(len(mz), len(it)); mz, it = mz[:n], it[:n]
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if not len(mz):
        return None
    ix = np.argsort(-it)[:top]
    mz, it = mz[ix], it[ix]
    ix = np.argsort(mz)
    it = it[ix] / it[ix].max()
    return mz, it

def ent_sim(a, b, tol=0.02):
    # spectral entropy similarity on merged peak list (unweighted entropy sim)
    ma, ia = a; mb, ib = b
    ma2 = ma.round(2); mb2 = mb.round(2)
    allmz = np.union1d(ma2, mb2)
    pa = np.zeros(len(allmz)); pb = np.zeros(len(allmz))
    pa[np.searchsorted(allmz, ma2)] = ia
    pb[np.searchsorted(allmz, mb2)] = ib
    s = pa + pb
    def H(v):
        v = v / v.sum()
        v = v[v > 0]
        return -(v * np.log(v)).sum()
    return 1.0 - (2 * H(s) - H(pa) - H(pb)) / np.log(2)

# group rows by (structure, adduct); parse CE
df["n_ce"] = df.collision_energy_ev.apply(lambda v: len(v) if v is not None else 0)
df["ce_key"] = df.collision_energy_ev.apply(lambda v: tuple(round(float(x), 1) for x in v) if v is not None else ())

groups = collections.defaultdict(list)
for r in df.itertuples(index=False):
    groups[(r.inchikey14, r.adduct)].append(r)

# molecules with merged + individual 40 + 60, NO individual 20 (test's most common incomplete pattern)
sel = []
for k, rows in groups.items():
    merged = [r for r in rows if r.n_ce > 1]
    ind = {r.ce_key: r for r in rows if r.n_ce == 1}
    if len(merged) == 1 and (40.0,) in ind and (60.0,) in ind and (20.0,) not in ind:
        sel.append((k, merged[0], ind[(40.0,)], ind[(60.0,)]))
print("query groups (merged + 40 + 60, no 20):", len(sel))
random.seed(11)
random.shuffle(sel)
sel = sel[:150]

# reference pool: one spectrum per (structure, adduct==q.adduct), per CE, other structures near precursor
by_add = collections.defaultdict(list)
for (ik, ad), rows in groups.items():
    for r in rows:
        if r.n_ce == 1:
            p = prep(r.ms2_mzs, r.ms2_normalized_intensities)
            if p is not None:
                by_add[ad].append((ik, r.ce_key[0], r.precursor_mz, p))
for ad in by_add:
    by_add[ad].sort(key=lambda t: t[2])
print("reference spectra per adduct:", {ad: len(v) for ad, v in by_add.items()})

def refs_for(ad, prec, lo=0.6):
    arr = by_add[ad]
    i0 = np.searchsorted([t[2] for t in arr], prec - lo)
    i1 = np.searchsorted([t[2] for t in arr], prec + lo)
    out = collections.defaultdict(list)  # structure -> list of (ce, prep)
    for ik, ce, pmz, p in arr[i0:i1]:
        out[ik].append((ce, p))
    return out

def recon_ce20(merged, ind40, ind60, tol=5e-6):
    # peaks of merged not matched by 40 or 60 individuals -> pseudo CE-20 spectrum
    mz_m, it_m = prep(merged.ms2_mzs, merged.ms2_normalized_intensities)
    u = np.concatenate([prep(ind40.ms2_mzs, ind40.ms2_normalized_intensities)[0],
                        prep(ind60.ms2_mzs, ind60.ms2_normalized_intensities)[0]])
    u = np.sort(u)
    keep = []
    for mz in mz_m:
        j = np.searchsorted(u, mz)
        hit = False
        for d in (-1, 0, 1):
            jj = min(max(j + d, 0), len(u) - 1)
            if abs(u[jj] - mz) <= tol * max(mz, 1.0):
                hit = True
        if not hit:
            keep.append(mz)
    return mz_m, np.array([1.0] * len(mz_m)), len(keep)

def score(query_list, refs, truth):
    # candidate score = mean over query spectra of max over structure CE-spectra of ent_sim
    scores = {}
    for q in query_list:
        per = {}
        for ik, ce_list in refs.items():
            best = max(ent_sim(q, p) for _, p in ce_list)
            per[ik] = best
        scores[id(q)] = per
    agg = collections.defaultdict(list)
    for q in query_list:
        for ik, v in scores[id(q)].items():
            agg[ik].append(v)
    mean = {ik: float(np.mean(v)) for ik, v in agg.items()}
    order = sorted(mean.items(), key=lambda kv: -kv[1])
    rank = next((i for i, (ik, _) in enumerate(order, 1) if ik == truth), 10**9)
    return rank, mean

rows = []
for (ik, ad), merged, ind40, ind60 in sel:
    refs = refs_for(ad, merged.precursor_mz)
    if len(refs) < 30:
        continue
    truth = ik
    mzM, itM, n_res = prep(merged.ms2_mzs, merged.ms2_normalized_intensities), None, None
    q_merged = [prep(merged.ms2_mzs, merged.ms2_normalized_intensities)]
    q_ind = [prep(ind40.ms2_mzs, ind40.ms2_normalized_intensities),
             prep(ind60.ms2_mzs, ind60.ms2_normalized_intensities)]
    q_all = q_merged + q_ind
    # reconstructed CE20 residual spectrum
    mz_m, it_m = prep(merged.ms2_mzs, merged.ms2_normalized_intensities)
    u40, i40 = prep(ind40.ms2_mzs, ind40.ms2_normalized_intensities)
    u60, i60 = prep(ind60.ms2_mzs, ind60.ms2_normalized_intensities)
    u = np.sort(np.concatenate([u40, u60]))
    keep = [j for j, mz in enumerate(mz_m) if (lambda j: not any(abs(u[min(max(j+d,0),len(u)-1)] - mz) <= 5e-6*max(mz,1.0) for d in (-1,0,1)))(np.searchsorted(u, mz))]
    q_rec = q_ind + ([(mz_m[keep], np.ones(len(keep)))] if len(keep) >= 5 else [])
    r1, _ = score(q_merged, refs, truth)
    r2, _ = score(q_ind, refs, truth)
    r3, _ = score(q_all, refs, truth)
    r4, _ = score(q_rec, refs, truth)
    rows.append(dict(truth=truth, n_refs=len(refs), n_res=len(keep),
                     r_merged=r1, r_ind=r2, r_all=r3, r_rec=r4))

res = pd.DataFrame(rows)
print("\nqueries scored:", len(res))
def mrr(col):
    return float(np.mean(np.where(res[col] <= 25, 1.0 / res[col], 0.0)))
print("\nMRR@25  merged-only:      %.4f" % mrr("r_merged"))
print("MRR@25  individuals-only: %.4f" % mrr("r_ind"))
print("MRR@25  all (p524 way):   %.4f" % mrr("r_all"))
print("MRR@25  ind + recon CE20: %.4f" % mrr("r_rec"))
print("\nmedian truth rank:", {c: int(res[c].median()) for c in ["r_merged", "r_ind", "r_all", "r_rec"]})
print("truth rank<=1:", {c: int((res[c] == 1).sum()) for c in ["r_merged", "r_ind", "r_all", "r_rec"]})
print("mean residual peaks:", round(res.n_res.mean(), 1))
res.to_csv(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\_a4_bench_ranks.csv", index=False)
