"""T15_POOL: r5-clean candidate-pool audit and controlled rescue prices.

Universe and base order follow n1_leakfree: 116 held keys, 1000-deep rows replacing
300-deep rows, neural z fusion + 0.25*z(popularity). The final-list proxy is the
resulting top 25. The priced replacement rule is exec'd from work/t15_pool_cell.py.
No notebook, Kaggle, or HANDOFF write is performed.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
MODELS = ("v10", "v9", "cp", "v11")
LAM = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
SIGNALS = ("v10", "v9", "cp", "v11", "popularity", "formula_consensus")
LAMBDAS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
DESTINATIONS = (10, 25)
DEPTH = 100
DRAWS_MATCHED = 2000
DRAWS_SCORE_JITTER = 200
SEED = 1513
OUT = W / "t15_pool.json"
CACHE = W / "t15_pool_Q.pkl"


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def z(v):
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))


def load_wcap_c41():
    """Execute the real p531wcap cell 41 definitions, never its __main__ runner."""
    p = next((ROOT / "kaggle/p531wcap").glob("*.ipynb"))
    nb = json.loads(p.read_text(encoding="utf8"))
    src = "".join(nb["cells"][41]["source"])
    g = {"__name__": "c2_test", "IS_RERUN": True, "NB_T0": time.time()}
    exec(compile(src, str(p) + ":cell41", "exec"), g)
    return g


def load_full():
    if CACHE.is_file():
        return pd.read_pickle(CACHE)
    c41 = load_wcap_c41()
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    hold = set((ROOT / "research/r1213/ft/hold_keys.txt").read_text().split())
    assert len(clean) == 116 and clean <= hold
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"]
            if str(r["qk"]) in clean}
    rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"]
                 if str(r["qk"]) in clean})
    assert set(rows) == clean
    pool_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    pool_df = pool_df[pool_df.qk.astype(str).isin(clean)]
    pop = {(str(a), str(b)): float(c) for a, b, c in
           zip(pool_df.qk, pool_df.skey, pool_df["pop"])}
    pool_keys = {qk: set(g.skey.astype(str)) for qk, g in pool_df.groupby(pool_df.qk.astype(str))}
    sp = pd.read_parquet(W / "r5_spectra.parquet")
    sp = sp[sp.key.astype(str).isin(clean)].copy()
    sp["key"] = sp.key.astype(str)
    spectra = {qk: g.copy() for qk, g in sp.groupby("key")}
    formula, metric_key = c41["_c2_chem"]()
    out = []
    for qk in sorted(rows):
        r = rows[qk]
        n = len(r["keys"])
        if n < 2 or qk not in spectra:
            continue
        assert all(np.isfinite(np.asarray(r[m], float)).all() for m in MODELS), qk
        keys = np.asarray([str(k) for k in r["keys"]], dtype=object)
        smiles = np.asarray([str(s) for s in r["smiles"]], dtype=object)
        pv = np.array([pop.get((qk, k), np.nan) for k in keys], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        raw = {m: np.asarray(r[m], float) for m in MODELS}
        Z = {m: z(raw[m]) for m in MODELS}
        nn = sum(LAM[m] * Z[m] for m in MODELS)
        base = nn + 0.25 * z(pv)
        order = np.argsort(-base, kind="stable")
        rank = np.empty(n, int)
        rank[order] = np.arange(1, n + 1)
        top = order[:25]
        tkey = truth[qk]
        truth_idx = int(np.flatnonzero(keys == tkey)[0]) if tkey in keys else None
        t0 = int(rank[truth_idx]) if truth_idx is not None and rank[truth_idx] <= 25 else 0
        formulas = np.asarray([formula(s) for s in smiles], dtype=object)
        # Exact formula-consensus component of cell 37 _fc_evidence_order: its
        # top-ten rank-weighted formula share, without separable docs/mass terms.
        fw = np.asarray([1.0 / math.sqrt(1 + i) for i in range(min(10, len(top)))])
        top10_forms = formulas[order[:10]]
        denom = float(fw.sum())
        fc = np.asarray([sum(float(fw[j]) for j in range(len(top10_forms))
                             if top10_forms[j] == f) / denom for f in formulas], float)
        sig = dict(v10=Z["v10"], v9=Z["v9"], cp=Z["cp"], v11=Z["v11"],
                   popularity=z(pv), formula_consensus=z(fc))
        g = spectra[qk]
        pol = set(g.pol.astype(str).str.lower())
        out.append(dict(qk=qk, h=half(qk), keys=keys, smiles=smiles, formulas=formulas,
                        raw=raw, Z=Z, pop=pv, signals=sig, base=base, order=order, rank=rank,
                        top=top, S=list(smiles[top]), top_keys=list(keys[top]), t0=t0,
                        truth_idx=truth_idx,
                        truth_pos=(int(rank[truth_idx] - 1) if truth_idx is not None else None),
                        truth_in_pool=tkey in pool_keys.get(qk, set()),
                        n_pool=len(pool_keys.get(qk, set())), n_scored=n,
                        weak=bool(pol <= {"positive", "pos", "+"}),
                        has_mh=bool(g.adduct.astype(str).eq("[M+H]+").any()),
                        metric=[metric_key(s) for s in smiles[top]]))
    assert len(out) == 116, len(out)
    pd.to_pickle(out, CACHE)
    return out


def audit(Q):
    hist = Counter(d["t0"] for d in Q)
    targets = [d for d in Q if d["t0"] == 0 and d["truth_idx"] is not None]
    rows = []
    for d in targets:
        ti = d["truth_idx"]
        outside = d["order"][25:]
        row = dict(qk=d["qk"], h=d["h"], weak=d["weak"], has_mh=d["has_mh"],
                   base_truth_rank=int(d["rank"][ti]), n_scored=d["n_scored"],
                   n_pool=d["n_pool"], truth_in_pool=d["truth_in_pool"])
        for sig in SIGNALS:
            values = d["signals"][sig]
            # Stable ties retain incumbent base order.
            ord_all = np.asarray(sorted(d["order"], key=lambda i: (-values[i], d["rank"][i])), int)
            ord_out = np.asarray(sorted(outside, key=lambda i: (-values[i], d["rank"][i])), int)
            row[sig] = dict(rank_all=int(np.flatnonzero(ord_all == ti)[0] + 1),
                            rank_outside=int(np.flatnonzero(ord_out == ti)[0] + 1),
                            best_outside=bool(ord_out[0] == ti),
                            value=float(values[ti]),
                            unique_values=int(len(np.unique(values))))
        rows.append(row)
    diag = dict(lists=len(Q), halves=dict(fit=sum(d["h"] == 0 for d in Q), test=sum(d["h"] == 1 for d in Q)),
                base_mrr25=float(np.mean([1.0 / d["t0"] if d["t0"] else 0.0 for d in Q])),
                truth_rank_hist=dict(sorted(hist.items())),
                absent_top25=int(sum(d["t0"] == 0 for d in Q)),
                pool_rank26plus=len(targets),
                absent_top25_truth_in_pool=int(sum(d["t0"] == 0 and d["truth_in_pool"] for d in Q)),
                absent_top25_truth_not_scored=int(sum(d["t0"] == 0 and d["truth_in_pool"] and d["truth_idx"] is None for d in Q)),
                absent_top25_truth_not_in_pool=int(sum(d["t0"] == 0 and not d["truth_in_pool"] for d in Q)),
                target_base_rank_hist=dict(sorted(Counter(r["base_truth_rank"] for r in rows).items())),
                target_weak=int(sum(r["weak"] for r in rows)), target_has_mh=int(sum(r["has_mh"] for r in rows)),
                full_scored_key_duplicates=int(sum(len(set(d["keys"])) != len(d["keys"]) for d in Q)))
    summary = {}
    for sig in SIGNALS:
        summary[sig] = dict(
            best_outside=int(sum(r[sig]["best_outside"] for r in rows)),
            outside_top3=int(sum(r[sig]["rank_outside"] <= 3 for r in rows)),
            outside_top5=int(sum(r[sig]["rank_outside"] <= 5 for r in rows)),
            outside_top10=int(sum(r[sig]["rank_outside"] <= 10 for r in rows)),
            signal_rank_le25=int(sum(r[sig]["rank_all"] <= 25 for r in rows)),
            median_rank_outside=float(np.median([r[sig]["rank_outside"] for r in rows])),
            median_rank_all=float(np.median([r[sig]["rank_all"] for r in rows])),
            constant_lists=int(sum(r[sig]["unique_values"] == 1 for r in rows)))
    return diag, summary, rows


def replacement_delta(d, j, dest):
    """Delta RR for replacing destination by base-order zero-based outsider j."""
    before = 1.0 / d["t0"] if d["t0"] else 0.0
    if j == d["truth_pos"]:
        return 1.0 / dest - before
    if d["t0"] == dest:
        return -before
    return 0.0


def run_config(Q, pick, sig, lam, dest, depth=DEPTH, overrides=None, details=False):
    deltas, fires = {}, []
    for d in Q:
        values = (d["signals"][sig][d["order"]] if overrides is None else overrides[d["qk"]])
        j = pick(values, lam, dest, depth)
        delta = 0.0 if j is None else replacement_delta(d, j, dest)
        deltas[d["qk"]] = delta
        if j is not None:
            fires.append((d, j, delta))
    fit_fires = sum(d["h"] == 0 for d, _, _ in fires)
    fd = [x for _, _, x in fires]
    ans = dict(signal=sig, lam=float(lam), dest=int(dest), depth=int(depth),
               units=float(sum(deltas.values())),
               half0=float(sum(v for q, v in deltas.items() if q in FIT_QKS)),
               half1=float(sum(v for q, v in deltas.items() if q in TEST_QKS)),
               fires=len(fires), fit_fires=int(fit_fires), test_fires=int(len(fires) - fit_fires),
               fix=int(sum(x > 1e-12 for x in fd)), hurt=int(sum(x < -1e-12 for x in fd)),
               neutral=int(sum(abs(x) <= 1e-12 for x in fd)))
    if details:
        ans["fire_rows"] = [dict(qk=d["qk"], h=d["h"], source_rank=int(j + 1), dest=int(dest),
                                 delta=float(delta), base_truth_rank=d["t0"],
                                 truth_base_rank_full=(int(d["rank"][d["truth_idx"]])
                                                       if d["truth_idx"] is not None else None),
                                 pick_is_truth=bool(j == d["truth_pos"])) for d, j, delta in fires]
    return ans


def select_config(results):
    """Fit half only: units, then fewer fit fires, lower lambda, fixed signal order."""
    return sorted(results, key=lambda r: (-r["half0"], r["fit_fires"], r["lam"],
                                          SIGNALS.index(r["signal"])))[0]


def slim(r):
    return {k: v for k, v in r.items() if k != "fire_rows"}


def matched_control(Q, actual, seed):
    """2000 random same-size replacements; preserve every actual source rank."""
    rng = np.random.default_rng(seed)
    fires = actual["fire_rows"]
    null = np.zeros(DRAWS_MATCHED)
    by_qk = {d["qk"]: d for d in Q}
    ranks = sorted((int(f["source_rank"]) for f in fires), reverse=True)
    for b in range(DRAWS_MATCHED):
        used, total = set(), 0.0
        for rank in ranks:
            choices = [d["qk"] for d in Q if d["n_scored"] >= rank and d["qk"] not in used]
            if not choices:
                raise RuntimeError("matched control cannot preserve source ranks")
            qk = str(rng.choice(choices))
            used.add(qk)
            total += replacement_delta(by_qk[qk], rank - 1, actual["dest"])
        null[b] = total
    units = actual["units"]
    return dict(draws=DRAWS_MATCHED, seed=int(seed), region=len(Q),
                source_rank_mix=dict(Counter(ranks)), mean=float(null.mean()),
                p95=float(np.quantile(null, 0.95)),
                p_ge=float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)))


def score_jitter_control(Q, pick, dest, seed):
    """Fit-selected random-score control over the SAME signal and lambda grids."""
    rng = np.random.default_rng(seed)
    test_units, full_units, fit_units, choices = [], [], [], []
    for _ in range(DRAWS_SCORE_JITTER):
        results = []
        for sig in SIGNALS:
            overrides = {d["qk"]: z(rng.normal(size=d["n_scored"]))[d["order"]] for d in Q}
            for lam in LAMBDAS:
                results.append(run_config(Q, pick, sig, lam, dest, overrides=overrides))
        best = select_config(results)
        fit_units.append(best["half0"])
        test_units.append(best["half1"])
        full_units.append(best["units"])
        choices.append((best["signal"], best["lam"]))
    test_units, full_units = np.asarray(test_units), np.asarray(full_units)
    return dict(draws=DRAWS_SCORE_JITTER, seed=int(seed), fit_selected=True,
                lambda_grid=list(LAMBDAS), signal_grid=list(SIGNALS),
                fit_mean=float(np.mean(fit_units)),
                test_mean=float(test_units.mean()), test_p95=float(np.quantile(test_units, 0.95)),
                full_mean=float(full_units.mean()), full_p95=float(np.quantile(full_units, 0.95)),
                selected_counts={f"{s}@{lam}": n for (s, lam), n in Counter(choices).items()},
                test_values=list(test_units))


def parity_check(Q, replace, actual):
    """Run the real replacement wrapper, not only its pick helper, on selected fires."""
    sig, lam, dest, depth = actual["signal"], actual["lam"], actual["dest"], actual["depth"]
    expected = {f["qk"]: f["source_rank"] for f in actual["fire_rows"]}
    observed = {}
    for d in Q:
        L = list(d["smiles"][d["order"]])
        values = d["signals"][sig][d["order"]]
        out, source_rank = replace(L, values, lam, dest, depth)
        assert out[:5] == L[:5] and len(out) == min(25, len(L)), (d["qk"], out[:5] == L[:5], len(out), source_rank, dest, len(L))
        assert len(set(out)) == len(set(L[:25])) or source_rank is not None, d["qk"]
        if source_rank is not None:
            observed[d["qk"]] = source_rank
            assert len(set(out)) >= len(set(L[:25])), d["qk"]
            assert out[dest - 1] == L[source_rank - 1]
            assert all(out[k] == L[k] for k in range(25) if k != dest - 1)
    assert observed == expected, (observed, expected)
    return len(observed)


def main():
    global FIT_QKS, TEST_QKS
    t0 = time.time()
    Q = load_full()
    FIT_QKS = {d["qk"] for d in Q if d["h"] == 0}
    TEST_QKS = {d["qk"] for d in Q if d["h"] == 1}
    diag, oracle, targets = audit(Q)
    g = {}
    cell_path = W / "t15_pool_cell.py"
    exec(compile(cell_path.read_text(encoding="utf8"), str(cell_path), "exec"), g)
    pick, replace = g["_t15_pool_pick"], g["_t15_pool_replace"]

    grid = []
    for dest in DESTINATIONS:
        for sig in SIGNALS:
            for lam in LAMBDAS:
                grid.append(run_config(Q, pick, sig, lam, dest))
    selected, per_signal = [], []
    for dest in DESTINATIONS:
        same_dest = [r for r in grid if r["dest"] == dest]
        best = select_config(same_dest)
        actual = run_config(Q, pick, best["signal"], best["lam"], dest, details=True)
        actual["dMRR"] = actual["units"] / len(Q)
        actual["parity_fires"] = parity_check(Q, replace, actual)
        actual["matched_control"] = matched_control(Q, actual, SEED + dest)
        actual["score_jitter_control"] = score_jitter_control(Q, pick, dest, SEED + 100 + dest)
        jt = actual["score_jitter_control"]["test_values"]
        actual["score_jitter_p_ge_test"] = float((np.sum(np.asarray(jt) >= actual["half1"] - 1e-12) + 1) /
                                                 (len(jt) + 1))
        selected.append(actual)
        print("SELECTED", json.dumps(slim(actual), default=str)[:1500], flush=True)
        for sig in SIGNALS:
            per_signal.append(select_config([r for r in same_dest if r["signal"] == sig]))
    result = dict(diagnostics=diag, signal_oracle=oracle, targets=targets,
                  rule=dict(form="replace one rank in 10..25 with best outsider; -log1p(base_position)+lambda*signal",
                            depth=DEPTH, lambda_grid=list(LAMBDAS), draws_matched=DRAWS_MATCHED,
                            draws_score_jitter=DRAWS_SCORE_JITTER, real_code=str(cell_path)),
                  grid=[slim(r) for r in grid], per_signal_fit_selected=[slim(r) for r in per_signal],
                  selected=selected, seconds=round(time.time() - t0, 1))
    # Do not bury the summary under 200 jitter values per arm in the printed log.
    OUT.write_text(json.dumps(result, indent=1), encoding="utf8")
    print(json.dumps(dict(diagnostics=diag, signal_oracle=oracle,
                          selected=[{k: v for k, v in r.items() if k not in ("score_jitter_control", "fire_rows")}
                                    for r in selected],
                          per_signal=per_signal), indent=1), flush=True)
    print("wrote", OUT, "seconds", result["seconds"], flush=True)


if __name__ == "__main__":
    main()
