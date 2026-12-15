import numpy as np, pandas as pd, pyarrow.parquet as pq, sys, collections, random
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
random.seed(11)

ROOT = r"C:\Users\adity\Downloads\Enveda\data"
f = pq.ParquetFile(ROOT + r"\train.parquet")
frames = []
for rg in range(3):
    t = f.read_row_group(rg, columns=["ingest_lib", "inchikey14", "adduct", "precursor_mz",
                                      "ms2_mzs", "ms2_normalized_intensities",
                                      "collision_energy_ev"]).to_pandas()
    frames.append(t[t.ingest_lib == "enveda-180"])
df = pd.concat(frames, ignore_index=True)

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

def ent_sim(a, b):
    ma, ia = a; mb, ib = b
    ma2 = ma.round(2); mb2 = mb.round(2)
    allmz = np.union1d(ma2, mb2)
    pa = np.zeros(len(allmz)); pb = np.zeros(len(allmz))
    pa[np.searchsorted(allmz, ma2)] = ia
    pb[np.searchsorted(allmz, mb2)] = ib
    s = pa + pb
    def H(v):
        v = v / v.sum(); v = v[v > 0]
        return -(v * np.log(v)).sum() if len(v) else 0.0
    d = 2 * H(s) - H(pa) - H(pb)
    return 1.0 - max(d, 0.0) / np.log(2)

df["n_ce"] = df.collision_energy_ev.apply(lambda v: len(v) if v is not None else 0)
df["ce_key"] = df.collision_energy_ev.apply(lambda v: tuple(round(float(x), 1) for x in v) if v is not None else ())
groups = collections.defaultdict(list)
for r in df.itertuples(index=False):
    groups[(r.inchikey14, r.adduct)].append(r)

by_add = collections.defaultdict(list)
for (ik, ad), rows in groups.items():
    for r in rows:
        if r.n_ce == 1:
            p = prep(r.ms2_mzs, r.ms2_normalized_intensities)
            if p is not None:
                by_add[ad].append((ik, r.precursor_mz, p))
for ad in by_add:
    by_add[ad].sort(key=lambda t: (t[1], t[0]))
precs_by_add = {ad: np.array([t[1] for t in v]) for ad, v in by_add.items()}

def refs_for(ad, prec, lo=0.6):
    p = precs_by_add[ad]
    i0 = np.searchsorted(p, prec - lo); i1 = np.searchsorted(p, prec + lo)
    out = collections.defaultdict(list)
    for ik, _, sp in by_add[ad][i0:i1]:
        out[ik].append(sp)
    return out

def mrr_of(qs, refs, truth):
    per = []
    for q in qs:
        best = {}
        for ik, lst in refs.items():
            b = -1.0
            for sp in lst:
                s = ent_sim(q, sp)
                if s > b:
                    b = s
            best[ik] = b
        per.append(best)
    agg = collections.defaultdict(list)
    for b in per:
        for ik, v in b.items():
            agg[ik].append(v)
    mean = {ik: float(np.mean(v)) for ik, v in agg.items()}
    order = sorted(mean.items(), key=lambda kv: -kv[1])
    r = next((i for i, (ik, _) in enumerate(order, 1) if ik == truth), 10**9)
    return r

def evaluate(tag, pick, n=80):
    sel = []
    for k, rows in groups.items():
        got = pick(rows)
        if got:
            sel.append((k, got))
    random.shuffle(sel)
    sel = sel[:n]
    rr = collections.defaultdict(list)
    for (ik, ad), qmap in sel:
        merged = qmap.get("merged")
        inds = [qmap[kk] for kk in sorted(qmap, key=str) if kk != "merged"]
        refs = refs_for(ad, merged.precursor_mz if merged is not None else inds[0].precursor_mz)
        if len(refs) < 30:
            continue
        q_merged = [prep(merged.ms2_mzs, merged.ms2_normalized_intensities)]
        q_inds = [prep(r.ms2_mzs, r.ms2_normalized_intensities) for r in inds]
        rr["merged_only"].append(mrr_of(q_merged, refs, ik))
        rr["ind_only"].append(mrr_of(q_inds, refs, ik))
        rr["p524_all"].append(mrr_of(q_merged + q_inds, refs, ik))
    res = {k: float(np.mean(np.where(np.array(v) <= 25, 1.0 / np.array(v), 0.0))) for k, v in rr.items()}
    med = {k: int(np.median(v)) for k, v in rr.items()}
    print(f"[{tag}] n={len(rr['p524_all'])}  merged_only={res['merged_only']:.4f} (med {med['merged_only']})  "
          f"ind_only={res['ind_only']:.4f} (med {med['ind_only']})  p524_all={res['p524_all']:.4f} (med {med['p524_all']})")
    return res

def pick_trio(rows):
    merged = [r for r in rows if r.n_ce > 1]
    ind = {r.ce_key: r for r in rows if r.n_ce == 1}
    if len(merged) == 1 and all(k in ind for k in [(20.0,), (40.0,), (60.0,)]):
        return {"merged": merged[0], **ind}
    return None

def pick_incomplete(rows):
    merged = [r for r in rows if r.n_ce > 1]
    ind = {r.ce_key: r for r in rows if r.n_ce == 1}
    if len(merged) == 1 and len(ind) >= 1 and (20.0,) not in ind:
        return {"merged": merged[0], **ind}
    return None

def pick_merged_only(rows):
    merged = [r for r in rows if r.n_ce > 1]
    ind = [r for r in rows if r.n_ce == 1]
    if len(merged) == 1 and len(ind) == 0:
        return {"merged": merged[0]}
    return None

evaluate("trio (all 3 CEs + merged)", pick_trio)
evaluate("incomplete (merged + subset, no CE20)", pick_incomplete)
evaluate("merged only", pick_merged_only, n=40)
