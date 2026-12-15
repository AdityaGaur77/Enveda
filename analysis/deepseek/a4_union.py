import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\adity\Downloads\Enveda\data"
df = pd.read_parquet(ROOT + r"\test.parquet")
df["n_ce"] = df.collision_energy_ev.apply(len)
df["ce_orig"] = df.collision_energy_orig.astype(str)

def pk(row):
    return np.asarray(row.ms2_mzs, float), np.asarray(row.ms2_normalized_intensities, float)

rows = []
for mid, g in df.groupby("molecule_id"):
    if len(g) < 2:
        continue
    merged = g[g.n_ce > 1]
    ind = g[g.n_ce == 1]
    if len(merged) == 0 or len(ind) == 0:
        continue
    m = merged.iloc[0]
    mz_m, it_m = pk(m)
    ind_by_ce = {}
    for _, r in ind.iterrows():
        ces = tuple(r.collision_energy_ev)
        ind_by_ce.setdefault(ces, []).append((pk(r)))
    # union of individual peaks (all CEs, ppm 5)
    uni_mz, uni_it = [], []
    for ces, lst in ind_by_ce.items():
        for mz, it in lst:
            uni_mz.append(mz); uni_it.append(it)
    uni_mz = np.concatenate(uni_mz); uni_it = np.concatenate(uni_it)
    order = np.argsort(uni_mz)
    u_mz, u_it = uni_mz[order], uni_it[order]
    def match(q, tol=5e-6):
        pos = np.searchsorted(u_mz, q)
        hit = np.zeros(len(q), bool)
        best = np.zeros(len(q))
        for d in (-1, 0, 1):
            j = np.clip(pos + d, 0, len(u_mz) - 1)
            near = np.abs(u_mz[j] - q) <= tol * np.maximum(q, 1.0)
            hit |= near
            best = np.where(near, np.maximum(best, u_it[j]), best)
        return hit, best
    hit, best = match(mz_m)
    cov = hit.mean()
    # intensity relation on matched peaks
    if hit.sum() > 10:
        corr_max = np.corrcoef(it_m[hit], best[hit])[0, 1]
    else:
        corr_max = np.nan
    rows.append(dict(mid=mid, n_merged=len(mz_m), cov=cov, corr=corr_max,
                     n_ind=len(ind), n_ce_kinds=len(ind_by_ce)))
r = pd.DataFrame(rows)
print("molecules with merged + >=1 individual:", len(r))
print("peak coverage: mean %.3f, median %.3f, >=95%%: %d" %
      (r["cov"].mean(), r["cov"].median(), int((r["cov"] >= 0.95).sum())))
print("intensity corr: mean %.3f median %.3f" % (r["corr"].mean(), r["corr"].median()))
print("n_ind:", r["n_ind"].value_counts().to_string())
print("n_ce_kinds:", r["n_ce_kinds"].value_counts().to_string())
print("molecules with merged + >=1 individual:", len(r))
print("peak coverage of merged by union(individuals): mean %.3f, median %.3f, >=95%%: %d" %
      (r.cov.mean(), r.cov.median(), int((r.cov >= 0.95).sum())))
print("intensity corr (merged vs max individual normalized): mean %.3f median %.3f" %
      (r.corr.mean(), r.corr.median()))
print("\nn_individual spectra distribution:", r.n_ind.value_counts().to_string())
print("distinct CE kinds per molecule:", r.n_ce_kinds.value_counts().to_string())
