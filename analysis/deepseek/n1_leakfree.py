"""N1_LEAKFREE: r5-clean-only prices for cell-41 votes, ISV, SIB and NET.

No r8, v69/web1208, notebook push, or Kaggle write. The r5 files have all four neural
scores but no library_max, ICE/GL scores, ExtLib/VT snapshots, or shipped lists.
The base order is the established r5 proxy: neural z sum + 0.25*z(pop), top 25.
Weak = positive-only spectra; ICE-covered = has [M+H]+; library guard is OPEN.
Fixed swap controls preserve the region, fire count, and challenger-rank mix.
"""
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
OUT = W / "n1_leakfree.json"
WORK = W / "n1_runtime"
MODELS = ("v10", "v9", "cp", "v11")
LAM = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
DRAWS = 2000
SEED = 1211


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def z(v):
    """a_lists.py pool z: finite-only mean/sd, nonfinite mapped to zero after nan_to_num."""
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))


def load_c41():
    p = next((ROOT / "kaggle/p531r2b").glob("*.ipynb"))
    nb = json.loads(p.read_text(encoding="utf8"))
    src = "".join(nb["cells"][41]["source"])
    g = {"__name__": "c2_test", "IS_RERUN": True, "NB_T0": time.time()}
    exec(src, g)
    return g


def load_lists(c41, order_mode="nnpop"):
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    hold = set((ROOT / "research/r1213/ft/hold_keys.txt").read_text().split())
    assert clean <= hold
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"] if str(r["qk"]) in clean}
    rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"] if str(r["qk"]) in clean})
    assert set(rows) == clean, (len(rows), len(clean))
    pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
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
        nn = sum(LAM[m] * z(r[m]) for m in MODELS)
        pv = np.array([pop.get((qk, str(k)), np.nan) for k in r["keys"]], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        if order_mode == "nnpop":
            base = nn + 0.25 * z(pv)
        elif order_mode == "nnonly":
            base = nn
        elif order_mode == "san":
            base = z(r["san"])
        else:
            raise ValueError(order_mode)
        order = np.argsort(-base, kind="stable")[:25]
        keys = [str(r["keys"][i]) for i in order]
        smis = [str(r["smiles"][i]) for i in order]
        raw = {m: {str(r["smiles"][i]): float(np.asarray(r[m], float)[i]) for i in order} for m in MODELS}
        g = spectra[qk]
        pol = set(g.pol.astype(str).str.lower())
        positive = pol <= {"positive", "pos", "+"}
        weak = bool(positive)
        has_mh = bool(g.adduct.astype(str).eq("[M+H]+").any())
        t = keys.index(truth[qk]) + 1 if truth[qk] in keys else 0
        out.append(dict(qk=qk, h=half(qk), keys=keys, S=smis, raw=raw, t=t,
                        weak=weak, has_mh=has_mh, n_pool=n,
                        formula=[formula(s) for s in smis], metric=[metric_key(s) for s in smis]))
    assert len(out) == 116, len(out)
    return out, spectra


def vote_data(Q):
    """Cell-41 arm-b rank-2 vote, with the unavailable ICE/GL fused terms omitted."""
    for d in Q:
        L = d["S"]
        lead, chal = L[:2]
        Z = {m: d["_c2_z"](L, d["raw"][m]) for m in MODELS} if "_c2_z" in d else None
        # filled by caller; this branch keeps vote_data independent of serialization
        d["Z"] = Z
        rl = [d["raw"][m].get(lead, np.nan) for m in MODELS]
        rc = [d["raw"][m].get(chal, np.nan) for m in MODELS]
        d["votes"] = int(sum(x > y for x, y in zip(rc, rl))) if np.isfinite(rl + rc).all() else 0
        d["fused_margin"] = float(sum(LAM[m] * (Z[m][chal] - Z[m][lead]) for m in MODELS))
        d["agreed_margin"] = float(min(Z[m][chal] - Z[m][lead] for m in MODELS))
        # Cell 41 arm b takes only list rank 2; unlike arm a it has no formula test.
        d["rank2_valid"] = bool(d["metric"][0] and d["metric"][1] and d["metric"][0] != d["metric"][1]
                                and chal not in {"", "C", "CC", "CCC"})


def prepare_votes(Q, c41):
    for d in Q:
        d["_c2_z"] = c41["_c2_z"]
    vote_data(Q)
    for d in Q:
        del d["_c2_z"]


def move_rank_list(d, rank):
    """Move 1-based challenger rank to rank 1 and old leader to rank 2, exactly cell 41/ISV."""
    L = list(d["S"])
    j = rank - 1
    assert 1 <= j < len(L)
    chal = L[j]
    return [chal, L[0]] + [s for s in L[1:] if s != chal]


def truth_rank_after(d, rank):
    L0 = d["S"]
    truth_key = d["keys"][d["t"] - 1] if d["t"] else None
    L1 = move_rank_list(d, rank)
    if truth_key is None:
        return 0
    # Current lists are metric-key unique; map the moved SMILES to its canonical key.
    smi = next(s for s, k in zip(L0, d["keys"]) if k == truth_key)
    return L1.index(smi) + 1


def delta_for(d, rank):
    def rr(t):
        return 1.0 / t if 1 <= t <= 25 else 0.0
    return rr(truth_rank_after(d, rank)) - rr(d["t"])


def select_fires(Q, predicate, cap, region):
    elig = [d for d in Q if region(d) and predicate(d)]
    elig.sort(key=lambda d: (-d["fused_margin"], -d["agreed_margin"], d["qk"]))
    return elig[:cap], elig


def make_move_fires(elig):
    return {d["qk"]: 2 for d in elig}


def apply_moves(Q, moves):
    out = []
    for d in Q:
        e = dict(d)
        if d["qk"] in moves:
            rank = int(moves[d["qk"]])
            e["S"] = move_rank_list(d, rank)
            e["keys"] = [d["keys"][d["S"].index(s)] for s in e["S"]]
            e["formula"] = [d["formula"][d["S"].index(s)] for s in e["S"]]
            e["metric"] = [d["metric"][d["S"].index(s)] for s in e["S"]]
            e["t"] = truth_rank_after(d, rank)
            e["applied_rank"] = rank
        out.append(e)
    return out


def random_moves(rng, region, moves):
    """Random lists, preserving every actual challenger rank; no list receives two moves."""
    by_qk = {d["qk"]: d for d in region}
    available = set(by_qk)
    ans = {}
    # Long moves first makes feasibility deterministic on short lists; random within each rank.
    ranks = sorted(moves.values(), reverse=True)
    for rank in ranks:
        cand = [qk for qk in sorted(available) if len(by_qk[qk]["S"]) >= rank]
        if not cand:
            return None
        qk = str(rng.choice(cand))
        ans[qk] = rank
        available.remove(qk)
    return ans


def price(name, base, fires, region, rng, baseline_note):
    """fires: qk -> challenger rank; region: post-baseline lists eligible for random moves."""
    fmap = {d["qk"]: d for d in base}
    assert set(fires) <= set(fmap)
    deltas = {qk: delta_for(fmap[qk], rank) for qk, rank in fires.items()}
    all_d = np.array([deltas.get(d["qk"], 0.0) for d in base], float)
    fired_rows = [fmap[qk] for qk in fires]
    null = []
    for _ in range(DRAWS):
        jm = random_moves(rng, region, fires)
        if jm is None:
            raise RuntimeError(f"cannot construct jitter for {name}")
        null.append(sum(delta_for(fmap[qk], rank) for qk, rank in jm.items()))
    null = np.asarray(null)
    units = float(all_d.sum())
    result = dict(name=name, baseline=baseline_note, region=len(region), fires=len(fires),
                  fix=int(sum(x > 1e-12 for x in deltas.values())),
                  hurt=int(sum(x < -1e-12 for x in deltas.values())),
                  neutral=int(sum(abs(x) <= 1e-12 for x in deltas.values())),
                  units=round(units, 6), half0=round(float(all_d[[d["h"] == 0 for d in base]].sum()), 6),
                  half1=round(float(all_d[[d["h"] == 1 for d in base]].sum()), 6),
                  jitter_mean=round(float(null.mean()), 6), jitter_p95=round(float(np.quantile(null, 0.95)), 6),
                  jitter_p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 6),
                  draws=DRAWS, move_ranks=dict(Counter(fires.values())),
                  fire_rows=[dict(qk=qk, rank=int(rank), delta=round(float(deltas[qk]), 6),
                                  truth_rank=fmap[qk]["t"], half=fmap[qk]["h"], weak=fmap[qk]["weak"],
                                  has_mh=fmap[qk]["has_mh"], votes=fmap[qk].get("votes")) for qk, rank in fires.items()])
    return result


def run_isv(base_after_r2b, original, spectra, r2b_moves, c41):
    if WORK.exists():
        shutil.rmtree(WORK)
    (WORK / "comp").mkdir(parents=True)
    sub = pd.DataFrame([(d["qk"], ";".join(d["S"])) for d in base_after_r2b], columns=["molecule_id", "smiles"])
    sub.to_csv(WORK / "submission.csv", index=False)
    if r2b_moves:
        pd.DataFrame([(d["qk"], ";".join(d["S"])) for d in original], columns=["molecule_id", "smiles"]).to_csv(
            WORK / "submission_pre_c2probe.csv", index=False)
    frames = []
    for qk, g in spectra.items():
        x = g[["key", "adduct", "precursor_mz", "mzs", "its"]].copy()
        x.columns = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
        frames.append(x)
    pd.concat(frames, ignore_index=True).to_parquet(WORK / "comp/test.parquet", index=False)
    state = {f"_{m}_out": {d["qk"]: d["raw"][m] for d in original} for m in MODELS}
    state["_audit"] = {"status": "applied"}
    g = dict(c41)
    g.update(__name__="isv_test", IS_RERUN=True, NB_T0=time.time(), COMP=str(WORK / "comp"), _C2_E160_STATE=state,
             ISV_PACK=str(ROOT / "work/ds_isdb"), ISV_CAP=15)
    exec((ROOT / "research/r1213/isdb_cell.py").read_text(encoding="utf8"), g)
    # The cell initializes its Kaggle defaults at exec time; override them after exec.
    g["ISV_PACK"] = str(ROOT / "work/ds_isdb")
    g["ISV_CAP"] = 15
    audit = g["_isv_run"](work=str(WORK), g=g)
    (W / "n1_isv_audit.json").write_text(json.dumps(audit, indent=1, default=str), encoding="utf8")
    return {e["mid"]: int(e["rank"]) for e in audit.get("fired", [])}, audit


def run_sib(base_after_r2b):
    import pyarrow.parquet as pq
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    ex = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14", "normalized_smiles"],
                       filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas().drop_duplicates("inchikey14")
    mols = [Chem.MolFromSmiles(s) for s in ex.normalized_smiles]
    ref = [gen.GetFingerprint(m) for m in mols if m is not None]
    assert len(ref) >= 200
    cache = {}
    def sib(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            cache[s] = max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), ref)) if m is not None else 0.0
        return cache[s]
    elig = []
    for d in base_after_r2b:
        if len(d["S"]) < 2:
            continue
        s1, s2 = sib(d["S"][0]), sib(d["S"][1])
        if s2 >= 0.7 and s2 > s1 + 0.2:
            elig.append((s2 - s1, d["qk"], s1, s2))
    elig.sort(reverse=True)
    return {qk: 2 for _, qk, _, _ in elig[:30]}, [dict(gap=float(a), qk=q, s1=float(b), s2=float(c)) for a, q, b, c in elig]


def run_net(base_after_r2b, original, spectra, r2b_moves):
    ndir = WORK / "net"
    ndir.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame([(d["qk"], ";".join(d["S"])) for d in base_after_r2b], columns=["molecule_id", "smiles"])
    sub.to_csv(ndir / "submission.csv", index=False)
    if r2b_moves:
        pd.DataFrame([(d["qk"], ";".join(d["S"])) for d in original], columns=["molecule_id", "smiles"]).to_csv(
            ndir / "submission_pre_c2probe.csv", index=False)
    frames = []
    for qk, g in spectra.items():
        x = g[["key", "adduct", "precursor_mz", "mzs", "its"]].copy()
        x.columns = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
        frames.append(x)
    test_path = ndir / "test.parquet"
    pd.concat(frames, ignore_index=True).to_parquet(test_path, index=False)
    src = (ROOT / "research/r1211/net_cell.py").read_text(encoding="utf8")
    src = src.split("\nif NET_ON:\n", 1)[0]
    g = {"__name__": "net_test", "IS_RERUN": True}
    exec(src, g)
    fired = g["_net_run"](work=str(ndir), test_path=str(test_path))
    return {str(qk): 2 for qk in fired}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    c41 = load_c41()
    Q, spectra = load_lists(c41)
    prepare_votes(Q, c41)
    nonweak_mh = lambda d: d["has_mh"] and not d["weak"] and len(d["S"]) >= 2
    weak_mh = lambda d: d["has_mh"] and d["weak"] and len(d["S"]) >= 2
    either_mh = lambda d: d["has_mh"] and len(d["S"]) >= 2
    valid = lambda d: d["rank2_valid"] and d["fused_margin"] > 0
    r2b, r2b_elig = select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, nonweak_mh)
    r2b_moves = make_move_fires(r2b)
    r2d, r2d_elig = select_fires(Q, lambda d: valid(d) and d["votes"] >= 3, 30, nonweak_mh)
    r2d3, r2d3_elig = select_fires(Q, lambda d: valid(d) and d["votes"] == 3, 30, nonweak_mh)
    r2w, r2w_elig = select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, weak_mh)
    # r2x = r2d plus the weak 4/4 pool; the strata are disjoint by construction.
    r2x = sorted(r2d + r2w, key=lambda d: (not d["weak"], -d["fused_margin"], -d["agreed_margin"], d["qk"]))
    results = []
    results.append(price("r2b 4/4 nonweak [M+H]+", Q, r2b_moves, [d for d in Q if nonweak_mh(d)], rng,
                         "pre-cell proxy"))
    results.append(price("r2d 3/4-only add-on", Q, make_move_fires(r2d3), [d for d in Q if nonweak_mh(d)], rng,
                         "pre-cell proxy; incremental to r2b"))
    results.append(price("r2d >=3/4 total", Q, make_move_fires(r2d), [d for d in Q if nonweak_mh(d)], rng,
                         "pre-cell proxy"))
    results.append(price("r2w 4/4 weak add-on", Q, make_move_fires(r2w), [d for d in Q if weak_mh(d)], rng,
                         "pre-cell proxy; incremental to r2d"))
    results.append(price("r2x total", Q, make_move_fires(r2x), [d for d in Q if either_mh(d)], rng,
                         "pre-cell proxy"))
    after_r2b = apply_moves(Q, r2b_moves)
    isv_moves, isv_audit = run_isv(after_r2b, Q, spectra, r2b_moves, c41)
    isv_region = [d for d in after_r2b if len(d["S"]) >= 2 and d["qk"] not in r2b_moves]
    results.append(price("ISV after r2b", after_r2b, isv_moves, isv_region, rng, "after proxy r2b; incremental"))
    sib_moves, sib_elig = run_sib(after_r2b)
    sib_region = [d for d in after_r2b if len(d["S"]) >= 2]
    results.append(price("SIB after r2b", after_r2b, sib_moves, sib_region, rng, "after proxy r2b; incremental"))
    net_moves = run_net(after_r2b, Q, spectra, r2b_moves)
    # NET can only act on a linked node. Recompute the linked set from the union of possible firing
    # regions by rerunning the cell is unnecessary: use all unchanged lists for the conservative null.
    net_region = [d for d in after_r2b if len(d["S"]) >= 2 and d["qk"] not in r2b_moves]
    results.append(price("NET after r2b", after_r2b, net_moves, net_region, rng,
                         "after proxy r2b; incremental; conservative all-unchanged-list null"))
    # Attach diagnostics without changing the one-line table metrics.
    diag = dict(lists=len(Q), halves=dict(fit=sum(d["h"] == 0 for d in Q), test=sum(d["h"] == 1 for d in Q)),
                base_truth_ranks=dict(Counter(d["t"] for d in Q)),
                nonweak_mh=sum(nonweak_mh(d) for d in Q), weak_mh=sum(weak_mh(d) for d in Q),
                all4_complete=len(Q), eligible=dict(r2b=len(r2b_elig), r2d=len(r2d_elig), r2d3=len(r2d3_elig), r2w=len(r2w_elig)),
                caps_binding=dict(r2b=len(r2b_elig) > 15, r2d=len(r2d_elig) > 30, r2w=len(r2w_elig) > 15,
                                  isv=int(isv_audit.get("stats", {}).get("eligible", 0)) > 15),
                isv_stats=isv_audit.get("stats"), isv_reason=isv_audit.get("reason"), sib_eligible=sib_elig,
                seconds=round(time.time() - t0, 1), draws=DRAWS, seed=SEED,
                missing=["library_max / frozen_candidate_evidence.parquet (library guard open)",
                         "ICE/GL member scores and their fused-margin terms",
                         "ExtLib/VT snapshots required by _weak_group (positive-only proxy used)",
                         "shipped post-STRAT lists (neural z + 0.25*z(pop) proxy used)",
                         "PS-T VT runtime state: PSQ, _lib, _pk, TOWER and pool parent spectra"])
    output = dict(results=results, diagnostics=diag)
    OUT.write_text(json.dumps(output, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf8")
    print(json.dumps(diag, indent=1, default=str))
    for r in results:
        print({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "units", "half0", "half1", "jitter_mean", "jitter_p95", "jitter_p_ge")})
    print("wrote", OUT, "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
