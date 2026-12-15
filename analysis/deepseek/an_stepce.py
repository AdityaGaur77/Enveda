"""Kill test an_stepce: drop / down-weight stepped-CE rows (len(ce_ev)>1, the '20,40,60' rows)
in the per-row neural channel of the bench_npc fusion.

Baseline (dsv4f/kill_fp): fused = z(sc) + z(gl) + z(pop), sc = mean over ALL rows of
cos_raw/T + fpw*fp_raw; gl = ftA GLACIER (molecule-level; no per-row values exist -> channel
untouched), pop = PubChem prior. 655 covered molecules (nn + ftA).

Row->spectrum alignment is EXACT: feat.peaks is recomputed per bench spectrum (the same
deterministic preprocessing dump_fp used), rows must map to kept spectra (n>=min_peaks, no
exception), and a monotone-assignment DP gives each row its set of possible producer spectra;
a row's stepped label is exact iff all possible producers agree.

Arms (molecule sc = weighted mean over rows; stepped row = len(ce_ev) > 1; single row = len <= 1,
i.e. one acquisition of known or unknown CE):
  S0  all rows (baseline; reproduces dsv4f 0.66238 and the shipped scores)
  S1  drop stepped rows iff the molecule also has a non-stepped row; stepped-only unchanged
  S2  down-weight stepped rows by w in {0.25, 0.5}:
      sc = (sum_nonstep + w*sum_step)/(n_nonstep + w*n_step); w=0 == S1. Grid {0, 0.25, 0.5}
      fixed before the test; family-selected on the fit half.
  S1s strict variant of the claim (drop only when a len==1 row exists) reported separately,
      not part of the selection family.
Control (ideas3_dsv4f): random Gaussian jitter on the fused score, same lambda grid {0, 0.25, 0.5},
300 draws, lambda fit-selected, test-half dMRR recorded per draw (all molecules + stepped subset).

Protocol: md5(mid) parity (0=fit, 1=test); tie-averaged MRR@25; paired dMRR vs S0 on the test half,
10k-resample bootstrap CI, rank-1 W/L; all-molecule AND stepped-subset rows reported.
"""
import hashlib, importlib.util, json, os, pickle, sys, types
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"; D = f"{ROOT}/work/r1bench"
B = f"{ROOT}/ext/sanpier__casmi-spectrum-model-v1"
GRID = [0.0, 0.25, 0.5]          # fixed before the test (task); 0.0 == S1
NDRAW = 300                      # >= 100 required
NBOOT = 10000

# feat.peaks recomputation (deterministic preprocessing, no model weights involved)
pk_mod = types.ModuleType("_r1_neural"); pk_mod.__path__ = [B]; sys.modules["_r1_neural"] = pk_mod
sp_ = importlib.util.spec_from_file_location("_r1_neural.features", os.path.join(B, "features.py"))
feat = importlib.util.module_from_spec(sp_); sys.modules[sp_.name] = feat; sp_.loader.exec_module(feat)
cfg = json.load(open(os.path.join(B, "config.json")))


def z(v):
    v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)


def half(mid): return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2


def mrr_tieavg(s, y):
    s = np.asarray(s, float); order = np.argsort(-s, kind="stable")
    ti = int(np.where(y[order] == 1)[0][0]); ss = s[order]
    lo = hi = ti
    while lo > 0 and ss[lo - 1] == ss[ti]: lo -= 1
    while hi + 1 < len(ss) and ss[hi + 1] == ss[ti]: hi += 1
    b = hi - lo + 1
    return float(np.mean([1.0 / (lo + j + 1) for j in range(b)]))


def rank1(s, y): return int(y[int(np.argmax(s))])


# ---------------------------------------------------------------- load + exact alignment
bench = {m["mid"]: m for m in json.load(open(f"{D}/bench_npc.json"))}
dump = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/glm/dump_npc.pkl", "rb"))
T, FPW = dump["temperature"], dump["fpw"]
gl_raw = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))

mols, align_fail, n_amb_lbl = [], [], 0
for mid, m in dump["mols"].items():
    bm = bench.get(mid)
    if bm is None:
        continue
    sps = bm["spectra"]
    kept = []                                    # (spectra index, n_processed, stepped)
    for k, s in enumerate(sps):
        try:
            _, n = feat.peaks(s["mz"], s["it"], s["prec"], cfg["max_peaks"])
            n = int(n)
        except Exception:
            continue
        if n < cfg["min_peaks"]:
            continue
        kept.append((k, n, len(s.get("ce_ev") or []) > 1))
    R, K = len(m["rows"]), len(kept)
    if R == 0 or K == 0:
        align_fail.append(mid); continue
    feas = [[(kept[k][1] == r["n"] and float(sps[kept[k][0]]["prec"]) == r["prec"]
              and sps[kept[k][0]].get("adduct") == r["adduct"]) for k in range(K)]
            for r in m["rows"]]
    # forward reachability of the monotone assignment
    reach = [[False] * K for _ in range(R)]
    for i in range(R):
        for k in range(K):
            if feas[i][k] and (i == 0 or any(reach[i - 1][:k])):
                reach[i][k] = True
    if not any(reach[R - 1]):
        align_fail.append(mid); continue
    # backward pass: keep only (i, k) on some complete monotone path
    suffix = [[False] * K for _ in range(R)]
    nxt = [True] * K
    for i in range(R - 1, -1, -1):
        cur = [False] * K
        for k in range(K):
            if not reach[i][k]:
                continue
            cur[k] = True if i == R - 1 else any(nxt[j] and j > k for j in range(K))
        suffix[i] = cur
        nxt = cur
    steps, lens = [], []
    for i in range(R):
        pr = [k for k in range(K) if reach[i][k] and suffix[i][k]]
        if not pr:
            align_fail.append(mid); break
        sts = {kept[k][2] for k in pr}
        if len(sts) > 1:
            n_amb_lbl += 1                      # producers disagree on type: label not exact
        steps.append(True in sts)
        # conservative ce_ev length: min over possible producers (a row is len==1 only if all are)
        lens.append(min((len(sps[kept[k][0]].get("ce_ev") or []) for k in pr), default=0)
                    if len(sts) == 1 else -1)
    else:
        step = np.array(steps, bool)
        lens = np.array(lens, int)
        gm = gl_raw.get(mid)
        if not gm:
            continue
        gl = np.array([gm.get(sm, np.nan) for sm in m["smiles"]], float)
        if not np.isfinite(gl).any():
            continue
        gl = np.nan_to_num(gl, nan=np.nanmin(gl))
        sc_rows = m["cos_raw"] / T + FPW * m["fp_raw"]          # (R, C) per-row neural channel
        mols.append(dict(mid=mid, y=m["y"], pop=m["pop"], gl=gl, sc_rows=sc_rows,
                         step=step, lens=lens,
                         has_step=bool(step.any()),
                         has_single=bool((~step).any()),
                         has_single1=bool((lens == 1).any()),
                         h=half(mid)))

print(f"covered molecules: {len(mols)}  | fit {sum(g['h']==0 for g in mols)} / test {sum(g['h']==1 for g in mols)}")
print(f"alignment failures: {len(align_fail)} {align_fail[:5]}  rows with type-ambiguous producer sets: {n_amb_lbl}")
stepped = [g for g in mols if g["has_step"]]
both = [g for g in mols if g["has_step"] and g["has_single"]]
only_step = [g for g in mols if g["has_step"] and not g["has_single"]]
both1 = [g for g in mols if g["has_step"] and g["has_single1"]]
print(f"covered: stepped mols {len(stepped)}, stepped+single {len(both)}, stepped-only {len(only_step)}, "
      f"stepped+strict-len1 {len(both1)}; stepped rows {int(sum(g['step'].sum() for g in mols))} "
      f"of {int(sum(g['step'].shape[0] for g in mols))} rows")
n_step_b = sum(1 for mm in bench.values() for s in mm["spectra"] if len(s.get("ce_ev") or []) > 1)
n_ms_b = sum(1 for mm in bench.values() if any(len(s.get("ce_ev") or []) > 1 for s in mm["spectra"]))
n_mb_b = sum(1 for mm in bench.values()
             if any(len(s.get("ce_ev") or []) > 1 for s in mm["spectra"])
             and any(len(s.get("ce_ev") or []) <= 1 for s in mm["spectra"]))
print(f"full bench (1016): stepped rows {n_step_b}, stepped mols {n_ms_b}, stepped+single mols {n_mb_b}")

# ---------------------------------------------------------------- arms
def mol_sc(g, w):
    """w = weight of stepped rows (None -> S1 drop rule)."""
    st, ns = g["step"], ~g["step"]
    if w is None:
        return g["sc_rows"][ns].mean(0) if (g["has_step"] and g["has_single"]) else g["sc_rows"].mean(0)
    if not g["has_step"]:
        return g["sc_rows"].mean(0)
    return (g["sc_rows"][ns].sum(0) + w * g["sc_rows"][st].sum(0)) / (ns.sum() + w * st.sum())


def mol_sc_strict(g):
    """S1s: drop stepped rows only when a len==1 row exists (same kept set as S1 when it fires)."""
    if g["has_step"] and g["has_single1"]:
        return g["sc_rows"][~g["step"]].mean(0)
    return g["sc_rows"].mean(0)


def fused(g, sc): return z(sc) + z(g["gl"]) + z(g["pop"])


base = [fused(g, g["sc_rows"].mean(0)) for g in mols]
base_mrr = np.array([mrr_tieavg(f, g["y"]) for f, g in zip(base, mols)])
print("baseline fused MRR tie-avg %.5f (fit %.5f / test %.5f)  [dsv4f ref 0.66238]" % (
    base_mrr.mean(), base_mrr[[i for i, g in enumerate(mols) if g["h"] == 0]].mean(),
    base_mrr[[i for i, g in enumerate(mols) if g["h"] == 1]].mean()))

rng = np.random.default_rng(0)
fit_idx = [i for i, g in enumerate(mols) if g["h"] == 0]
test_idx = [i for i, g in enumerate(mols) if g["h"] == 1]
step_idx_all = [i for i, g in enumerate(mols) if g["has_step"]]


def paired(name, sc_of, subset=None):
    sub = set(subset) if subset is not None else None
    dm_fit = [mrr_tieavg(fused(mols[i], sc_of(mols[i])), mols[i]["y"]) - base_mrr[i]
              for i in fit_idx if sub is None or i in sub]
    dm_test, W, L = [], 0, 0
    for i in (test_idx if sub is None else [i for i in test_idx if i in sub]):
        f = fused(mols[i], sc_of(mols[i]))
        dm_test.append(mrr_tieavg(f, mols[i]["y"]) - base_mrr[i])
        a, b = rank1(f, mols[i]["y"]), rank1(base[i], mols[i]["y"])
        W += (a and not b); L += (b and not a)
    dm_test = np.array(dm_test)
    boots = np.array([dm_test[rng.integers(0, len(dm_test), len(dm_test))].mean() for _ in range(NBOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print("%-24s fit %+ .4f | test %+ .4f [ %+ .4f, %+ .4f ] | W-L %+ d (W %d L %d)" % (
        name, np.mean(dm_fit), dm_test.mean(), lo, hi, W - L, W, L))
    return np.mean(dm_fit), float(dm_test.mean()), lo, hi, W - L


print("\n--- arms (grid fixed before test) ---")
res = {}
for w in GRID:
    sc_of = (lambda g: mol_sc(g, None)) if w == 0.0 else (lambda g, w=w: mol_sc(g, w))
    res[w] = paired(f"S2 w={w}" if w else "S1 drop (w=0)", sc_of)

w_star = max(GRID, key=lambda w: res[w][0])
fit_d, test_d, lo, hi, wl = res[w_star]
arm_name = "S1 drop (w=0)" if w_star == 0.0 else f"S2 w={w_star}"
print(f"\nfit-selected arm: {arm_name}")
print("\n--- selected arm on the stepped subset (%d molecules) ---" % len(step_idx_all))
sc_of = (lambda g: mol_sc(g, None)) if w_star == 0.0 else (lambda g: mol_sc(g, w_star))
res_sub = paired(f"{arm_name} [stepped]", sc_of, step_idx_all)

print("\n--- strict variant (claim's literal reading: drop only when a len==1 row exists) ---")
paired("S1s strict drop", mol_sc_strict)

# ---------------------------------------------------------------- jitter control
print("\n--- random-jitter control (same grid, %d draws, fit-selected) ---" % NDRAW)
j_all, j_step = [], []
for rep in range(NDRAW):
    eps = [rng.normal(size=len(g["y"])) for g in mols]
    dj_all, dj_step = {}, {}
    for w in GRID:
        da, ds = [], []
        for i in fit_idx:
            g = mols[i]
            d = mrr_tieavg(base[i] + w * z(eps[i]), g["y"]) - base_mrr[i]
            da.append(d)
            if g["has_step"]:
                ds.append(d)
        dj_all[w] = float(np.mean(da)); dj_step[w] = float(np.mean(ds))
    wa = max(GRID, key=lambda w: dj_all[w])
    ws = max(GRID, key=lambda w: dj_step[w])
    ta = float(np.mean([mrr_tieavg(base[i] + wa * z(eps[i]), mols[i]["y"]) - base_mrr[i] for i in test_idx]))
    ts = float(np.mean([mrr_tieavg(base[i] + ws * z(eps[i]), mols[i]["y"]) - base_mrr[i]
                        for i in test_idx if mols[i]["has_step"]]))
    j_all.append(ta); j_step.append(ts)
j_all, j_step = np.array(j_all), np.array(j_step)
for nm, v in (("jitter all-mol test", j_all), ("jitter stepped test", j_step)):
    print("%-22s mean %+ .5f  p50 %+ .5f  p95 %+ .5f" % (nm, v.mean(), np.percentile(v, 50), np.percentile(v, 95)))
print("arm all-mol test %+ .5f vs jitter draws: above %.1f%% (p50 %+ .5f)" % (
    test_d, 100 * (j_all < test_d).mean(), np.percentile(j_all, 50)))
print("arm stepped-subset test %+ .5f vs stepped jitter draws: above %.1f%% (p50 %+ .5f)" % (
    res_sub[1], 100 * (j_step < res_sub[1]).mean(), np.percentile(j_step, 50)))
