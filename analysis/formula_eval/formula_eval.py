"""Offline evaluation of the "formula tier": restrict a test molecule's candidate universe to structures whose
molecular formula equals the known formula of the molecule, and measure what that does to MRR@25 / top-1.

Offline analogue of the test-time condition
-------------------------------------------
On the hidden test every query spectrum is a spectrally identical duplicate of an `enveda-180` train row, so the
query's *formula* is free: it is the formula of the duplicate's structure (HANDOFF.md 11-27 forensics, item 2).
The panel used here (`ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark`, 250 `enveda-np-examples`
structures, 1,184 timsTOF spectra) has no such duplicate, so the same condition is simulated the honest way:

  * the target formula is computed with RDKit from the *truth's own structure* (never from any spectrum), and
  * the mask decides only which candidates are visible: `lib` (everything visible), `nospec` (the structure's own
    spectra hidden, structure stays in the pool), `dbdrop` (structure removed from the pool).

Nothing is ever *added* to a candidate table: the universe of a molecule is always a subset of the rows the panel
benchmark already published for that mask, so a `dbdrop` molecule can never get its own structure back through
the back door. Assertions A4/A5 below enforce that.

Strategies
----------
  incumbent_lib            the panel's published main-channel ranking, variant `pop mu=0.15 top60`
                           (reproduced here from `main_candidates.parquet`; verified against
                           `results_main_channel.json` before anything else runs)
  formula_filter_only      incumbent top-25, drop entries whose formula != the target formula, keep the order.
                           Provably lossless for MRR@25 and hit@25; asserted, not hoped.
  formula_universe_ranked  rank the full same-formula subset of the panel candidate table with the untrained
                           MetFrag-lite scorer (`frag_rescore.py`, copied verbatim), tie-break = incumbent order.
                           Candidates whose structure is not available offline get the null fallback
                           (`tanimoto_to_null`: the fingerprint term has no reference, so it contributes 0).
  formula_universe_ranked_struct_only
                           the same ranking on the universe restricted to entries with a known structure; a
                           coverage-controlled diagnostic (the truth can be missing here, and then scores 0).

usage:
    python analysis/formula_eval/formula_eval.py            # uses cache/ when present
    python analysis/formula_eval/formula_eval.py --rebuild  # recompute every cache
    python analysis/formula_eval/formula_eval.py --limit 20 # smoke test
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CACHE = os.path.join(HERE, "cache")
BENCH = os.path.join(ROOT, "ext", "dmitriigluzdov__casmi26-natural-product-panel-benchmark")
TRAIN = os.path.join(ROOT, "data", "train.parquet")

# panel scenario name -> short mask name used everywhere in the outputs
MASK_OF = {
    "reference_in_other_libraries": "lib",
    "structure_in_pool_no_reference": "nospec",
    "structure_removed_from_pool": "dbdrop",
}
MASKS = ["lib", "nospec", "dbdrop"]
LIB_TAU = 0.9          # the panel's own "library evidence is strong" threshold (unused here, kept for reference)
MU, TOPN = 0.15, 60    # published main-list setting: z(ranker) + 0.15 * popularity inside the top 60 distinct keys
K = 25                 # metric cut-off (MRR@25)

# key -> structure tables available offline. Ordered; first writer wins. The last three columns are the ones that
# matter: (path relative to the repo root, key column, smiles column). See RESULTS.md for the coverage they buy.
STRUCT_SOURCES = [
    (r"work\cache\train_structs.parquet", "key", "smiles"),
    (r"ext\ahmedberatozer__casmi26-v2-pool\pool_meta.parquet", "key", "smiles"),
    (r"work\out_v66_eng1_all.parquet", "key", "smiles"),
    (r"work\genlib\gen_sub.parquet", "ik14", "smiles"),
    (r"work\synth_ds\struct_cache.parquet", "key", "canonical"),
    (r"work\genrank\cands.parquet", "key", "smiles"),
    (r"work\graft\panel_products_sim.parquet", "key", "smiles"),
    (r"work\graft\panel_products_sibling.parquet", "key", "smiles"),
    (r"work\graft\panel2_products_prec5.parquet", "key", "smiles"),
    (r"work\genrank\products.parquet", "key", "smiles"),
    (r"work\genrank\products_gor.parquet", "key", "smiles"),
    (r"work\out_v69-fair1\eng1_rows.parquet", "key", "smiles"),
]

sys.path.insert(0, HERE)
import frag_rescore as fr  # noqa: E402  (copied verbatim from kout_vt/frag_rescore.py)

RDLogger.DisableLog("rdApp.*")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def formula_of(smiles):
    """RDKit molecular formula, or None if the SMILES does not parse."""
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else None


# --------------------------------------------------------------------------------------------------------------
# caches
# --------------------------------------------------------------------------------------------------------------
def cached(name, builder, rebuild=False):
    """Parquet cache in `cache/`; every cache is built over the *full* panel so `--limit` runs stay valid."""
    path = os.path.join(CACHE, name)
    if os.path.exists(path) and not rebuild:
        return pd.read_parquet(path)
    os.makedirs(CACHE, exist_ok=True)
    return builder(path)


def build_panel_spectra(path):
    """The 1,184 `enveda-np-examples` spectra of the panel, from the competition train file."""
    t = pq.read_table(
        TRAIN,
        columns=["ingest_lib", "inchikey14", "adduct", "ionization_mode", "precursor_mz",
                 "ms2_mzs", "ms2_normalized_intensities"],
        filters=[("ingest_lib", "=", "enveda-np-examples")],
    ).to_pandas()
    t = t[t.inchikey14.notna()]
    t.to_parquet(path, index=False)
    return t


def build_truth_formula(path):
    """Formula per panel molecule, computed from the truth's own structure (train_structs key -> smiles)."""
    ts = pd.read_parquet(os.path.join(ROOT, r"work\cache\train_structs.parquet"), columns=["key", "smiles"])
    key2smi = dict(zip(ts.key, ts.smiles))
    molecules = list(pd.read_parquet(os.path.join(BENCH, "panel.parquet")).molecule)
    rows = []
    for m in molecules:
        smi = key2smi.get(m)
        rows.append(dict(molecule=m, smiles=smi, formula=formula_of(smi)))
    out = pd.DataFrame(rows)
    out.to_parquet(path, index=False)
    return out


def build_structures(path, need):
    """key -> smiles for every candidate key we can resolve from local tables (first table wins)."""
    os.makedirs(CACHE, exist_ok=True)
    out = {}
    rows = []
    for rel, kc, sc in STRUCT_SOURCES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            log(f"  structure source missing: {rel}")
            continue
        d = pd.read_parquet(p, columns=[kc, sc]).dropna()
        hit = 0
        for k, s in zip(d[kc].astype(str).values, d[sc].values):
            if k in need and k not in out and isinstance(s, str) and s:
                out[k] = s
                hit += 1
        log(f"  structures {rel}: +{hit}")
    df = pd.DataFrame({"key": list(out), "smiles": list(out.values())})
    df.to_parquet(path, index=False)
    return df


# --------------------------------------------------------------------------------------------------------------
# panel tables
# --------------------------------------------------------------------------------------------------------------
def load_candidates():
    mc = pd.read_parquet(os.path.join(BENCH, "main_candidates.parquet"))
    mc = mc.sort_values(["scenario", "molecule", "rank"], kind="stable").reset_index(drop=True)
    mc["mask"] = mc.scenario.map(MASK_OF)
    return mc


def incumbent_list(g):
    """The panel's published main-list order: distinct keys of the top `TOPN` rows, re-ordered by
    z(ranker_score) + MU * popularity, generated candidates pinned to their positions (`gen_fixed=True`).

    Verified against `results_main_channel.json` variant `pop mu=0.15 top60` (0.980 / 0.9883 / 0.3605)."""
    keys = g.candidate_key.values
    score = g.ranker_score.values.astype(np.float64)
    pop = g.popularity.values.astype(np.float64)
    is_gen = g.pool_row.values < 0
    seen, idx = set(), []
    for i, k in enumerate(keys):
        if k not in seen:
            seen.add(k)
            idx.append(i)
        if len(idx) >= TOPN:
            break
    idx = np.asarray(idx)
    s = score[idx]
    z = (s - s.mean()) / (s.std() + 1e-9)
    gen = is_gen[idx]
    f = z + MU * np.where(gen, 0.0, pop[idx])
    order = np.empty(len(idx), np.int64)
    nongen = np.flatnonzero(~gen)
    order[gen] = np.flatnonzero(gen)
    order[~gen] = nongen[np.argsort(-f[nongen], kind="stable")]
    idx = idx[order]
    return list(keys[idx])


def rr(lst, key, k=K):
    for j, c in enumerate(lst[:k]):
        if c == key:
            return 1.0 / (j + 1)
    return 0.0


def rank_and_score(score_by_key, tiebreak_by_key):
    """Descending score, ties broken by the incumbent order (`tanimoto_to_null` fallback)."""
    return sorted(score_by_key, key=lambda k: (-score_by_key[k], tiebreak_by_key[k]))


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="recompute every cache")
    ap.add_argument("--limit", type=int, default=0, help="only the first N molecules (smoke test)")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()

    log("loading panel candidate table")
    mc = load_candidates()
    need = set(mc.candidate_key)
    panel = pd.read_parquet(os.path.join(BENCH, "panel.parquet"))
    molecules = list(panel.molecule)
    if args.limit:
        molecules = molecules[: args.limit]
        mc = mc[mc.molecule.isin(molecules)]

    # --- spectra -------------------------------------------------------------------------------------------
    spect = cached("panel_spectra.parquet", build_panel_spectra, args.rebuild)
    log(f"spectra: {len(spect)} rows, {spect.inchikey14.nunique()} structures")

    # the panel's "scorer key" merges a few InChIKey14s (16 of the 250 molecules): collect the spectra of every
    # alias of the key, exactly like main_tables.py does with raw2key. Verified against panel.n_spectra below.
    ts_alias = pd.read_parquet(os.path.join(ROOT, r"work\cache\train_structs.parquet"),
                               columns=["key", "inchikey14", "rawkey"])
    alias = {}
    for r in ts_alias.itertuples():
        alias.setdefault(r.key, set()).update({r.key, r.inchikey14, r.rawkey})
    rows_of = {}
    for r in spect.itertuples():
        rows_of.setdefault(r.inchikey14, []).append(r)

    spectra_of = {}
    n_spec_mapped = {}
    for mol in molecules:
        lst = []
        for ik in alias.get(mol, {mol}):
            for r in rows_of.get(ik, []):
                mz = np.asarray(r.ms2_mzs, float)
                it = np.asarray(r.ms2_normalized_intensities, float)
                if not len(mz):
                    continue
                lst.append(dict(mz=mz, it=it, mode=1 if r.ionization_mode == "positive" else -1,
                                adduct=r.adduct, prec=float(r.precursor_mz)))
        spectra_of[mol] = lst
        n_spec_mapped[mol] = len(lst)
    n_spec_ok = sum(n_spec_mapped[m] == int(n) for m, n in zip(panel.molecule, panel.n_spectra) if m in molecules)
    log(f"spectra per molecule matches panel.n_spectra for {n_spec_ok}/{len(molecules)} molecules "
        f"({sum(n_spec_mapped.values())} spectra)")

    # --- target formula (from the truth's own structure) ----------------------------------------------------
    tf = cached("truth_formula.parquet", build_truth_formula, args.rebuild)
    tf = tf[tf.molecule.isin(molecules)]
    target = dict(zip(tf.molecule, tf.formula))
    log(f"target formulas: {sum(v is not None for v in target.values())}/{len(target)}")

    # --- structures for scoring -----------------------------------------------------------------------------
    st = cached("panel_structures.parquet", lambda p: build_structures(p, need), args.rebuild)
    key2smi = dict(zip(st.key, st.smiles))
    log(f"structures: {len(set(key2smi) & need)}/{len(need)} candidate keys resolved")

    # sanity: a resolved structure must carry the formula the panel table reports for that key
    fchk = {k: formula_of(s) for k, s in key2smi.items()}
    mc["smi_formula"] = mc.candidate_key.map(fchk)

    # --- per-molecule universe, incumbents, scores ----------------------------------------------------------
    log("building universes and incumbents")
    recs = []
    frag_cache = {}
    n_scored = 0
    n_formula_mismatch = 0
    sp_unused = 0
    for (mask, mol), g in mc.groupby(["mask", "molecule"], observed=True, sort=True):
        target_f = target.get(mol)
        inc = incumbent_list(g)
        g2 = g.drop_duplicates("candidate_key", keep="first")
        fmap = dict(zip(g2.candidate_key, g2.formula))
        truth_rows = g2[g2.is_truth]
        truth_key = truth_rows.candidate_key.iloc[0] if len(truth_rows) else None
        gold = mol if truth_key is None else truth_key
        universe = g2[g2.formula == target_f]

        inc_pos = {k: i for i, k in enumerate(inc)}
        tbl_pos = {k: i for i, k in enumerate(g2.candidate_key)}

        # strategy 1: incumbent top-25
        inc25 = inc[:K]

        # strategy 2: drop wrong-formula entries from the incumbent top-25, keep the order
        filt = [k for k in inc25 if fmap.get(k) == target_f]

        # derived variant: refill the dropped slots with the next same-formula candidates in incumbent order
        order_full = inc + [k for k in g2.candidate_key if k not in inc_pos]
        extra = [k for k in order_full if fmap.get(k) == target_f and k not in set(filt)]
        backfill = filt + extra[: max(0, K - len(filt))]

        # strategy 3: rank the whole same-formula universe with the MetFrag-lite scorer
        cand_keys = list(universe.candidate_key)
        resolvable = []
        for k in cand_keys:
            s = key2smi.get(k)
            if s is None:
                resolvable.append(None)
                continue
            if fchk.get(k) != fmap.get(k):     # a key that resolves to a different formula is not this candidate
                n_formula_mismatch += 1
                resolvable.append(None)
                continue
            resolvable.append(s)
        spectra = spectra_of.get(mol, [])
        if not spectra:
            sp_unused += 1
        scores = {}
        smi_ok = [s for s in resolvable if s is not None]
        if smi_ok:
            vals = fr.score_molecule(spectra, smi_ok, cache=frag_cache)
            n_scored += len(smi_ok)
            j = 0
            for k, s in zip(cand_keys, resolvable):
                if s is None:
                    scores[k] = 0.0        # tanimoto_to_null: no structure, so the fingerprint term has no reference
                else:
                    v = vals[j]
                    j += 1
                    scores[k] = 0.0 if v is None else float(v)
        else:
            scores = {k: 0.0 for k in cand_keys}
        tie = {k: inc_pos.get(k, K + tbl_pos[k]) for k in cand_keys}
        ranked_full = rank_and_score(scores, tie)
        ranked = ranked_full[:K]

        # diagnostic: universe restricted to entries with a known structure (coverage-controlled)
        ks_struct = [k for k in cand_keys if k in key2smi]
        ranked_struct = rank_and_score({k: scores[k] for k in ks_struct},
                                       {k: tie[k] for k in ks_struct})[:K]

        truth_in_universe = bool(truth_key is not None and truth_key in set(cand_keys))
        truth_formula_ok = bool(truth_key is not None and fmap.get(truth_key) == target_f)
        n_univ = len(cand_keys)
        k_rnd = min(K, n_univ)
        r = dict(mask=mask, molecule=mol,
                 n_universe=n_univ,
                 n_universe_struct=len(ks_struct),
                 incumbent=rr(inc25, gold),
                 incumbent_top1=int(rr(inc25, gold) == 1.0),
                 formula_filter_only=rr(filt, gold),
                 formula_filter_backfill=rr(backfill, gold),
                 formula_universe_ranked=rr(ranked, gold),
                 formula_universe_ranked_top1=int(rr(ranked, gold) == 1.0),
                 struct_only=rr(ranked_struct, gold),
                 truth_in_universe=int(truth_in_universe),
                 truth_rank_universe=int(ranked_full.index(truth_key) + 1) if truth_in_universe else 0,
                 random_mrr25=float(sum(1.0 / i for i in range(1, k_rnd + 1)) / n_univ) * int(truth_in_universe)
                 if n_univ else 0.0,
                 random_mrr25_cond=float(sum(1.0 / i for i in range(1, k_rnd + 1)) / n_univ) if n_univ else 0.0,
                 truth_formula_matches=int(truth_formula_ok),
                 truth_in_incumbent25=int(truth_key in inc25),
                 truth_retained_by_filter=int(truth_key in filt),
                 truth_structure_known=int(truth_key in key2smi),
                 n_filtered=len(filt),
                 n_backfill=len(backfill),
                 target_formula=target_f)
        recs.append(r)

        # A5: the truth structure must never re-enter a dbdrop universe
        if mask == "dbdrop":
            assert not ((g2.pool_row >= 0) & (g2.candidate_key == mol)).any(), \
                f"truth structure present in the dbdrop candidate table: {mol}"

    R = pd.DataFrame(recs)
    R.to_csv(os.path.join(args.out, "per_molecule.csv"), index=False)
    log(f"scored {n_scored} candidate structures with frag_rescore (numba={fr.HAVE_NUMBA}); "
        f"{n_formula_mismatch} key->smiles mappings rejected on formula, {sp_unused} molecules without spectra")

    # --- summary + assertions ------------------------------------------------------------------------------
    def summ(sub):
        m_inc = float(sub.incumbent.mean())
        m_filt = float(sub.formula_filter_only.mean())
        m_univ = float(sub.formula_universe_ranked.mean())
        m_str = float(sub.struct_only.mean())
        return dict(
            n_molecules=int(len(sub)),
            mrr25_incumbent=m_inc,
            top1_incumbent=float(sub.incumbent_top1.mean()),
            hit25_incumbent=float((sub.incumbent > 0).mean()),
            mrr25_formula_filter_only=m_filt,
            top1_formula_filter_only=float((sub.formula_filter_only == 1).mean()),
            hit25_formula_filter_only=float((sub.formula_filter_only > 0).mean()),
            mrr25_formula_filter_backfill=float(sub.formula_filter_backfill.mean()),
            top1_formula_filter_backfill=float((sub.formula_filter_backfill == 1).mean()),
            list_len_formula_filter_backfill=float(sub.n_backfill.mean()),
            mrr25_formula_universe_ranked=m_univ,
            top1_formula_universe_ranked=float(sub.formula_universe_ranked_top1.mean()),
            hit25_formula_universe_ranked=float((sub.formula_universe_ranked > 0).mean()),
            mrr25_formula_universe_ranked_struct_only=m_str,
            hit25_formula_universe_ranked_struct_only=float((sub.struct_only > 0).mean()),
            universe_mean=float(sub.n_universe.mean()),
            universe_median=float(sub.n_universe.median()),
            universe_p90=float(sub.n_universe.quantile(0.9)),
            universe_max=int(sub.n_universe.max()),
            incumbent_list_len_mean=float(sub.n_filtered.mean()),
            dropped_by_filter_mean=float(K - sub.n_filtered.mean()),
            truth_in_universe=float(sub.truth_in_universe.mean()),
            truth_in_incumbent_top25=float(sub.truth_in_incumbent25.mean()),
            truth_retained_by_formula_filter=float(sub.loc[sub.truth_in_incumbent25 == 1, "truth_retained_by_filter"].mean())
            if (sub.truth_in_incumbent25 == 1).any() else float("nan"),
            truth_formula_matches_target=float(sub.truth_formula_matches.mean()),
            truth_structure_known=float(sub.truth_structure_known.mean()),
            universe_structure_coverage=float(sub.n_universe_struct.sum() / sub.n_universe.sum()),
            delta_mrr25_filter=float((sub.formula_filter_only - sub.incumbent).mean()),
            delta_mrr25_universe=m_univ - m_inc,
            delta_mrr25_struct_only=m_str - m_inc,
            random_mrr25=float(sub.random_mrr25.mean()),
            truth_rank_universe_median=float(sub.loc[sub.truth_in_universe == 1, "truth_rank_universe"].median())
            if (sub.truth_in_universe == 1).any() else float("nan"),
            mrr25_formula_universe_ranked_given_truth=float(
                sub.loc[sub.truth_in_universe == 1, "formula_universe_ranked"].mean())
            if (sub.truth_in_universe == 1).any() else float("nan"),
            random_mrr25_given_truth=float(sub.loc[sub.truth_in_universe == 1, "random_mrr25_cond"].mean())
            if (sub.truth_in_universe == 1).any() else float("nan"),
        )

    per_mask = {m: summ(R[R["mask"] == m]) for m in MASKS}
    overall = summ(R)

    def assert_eq(name, ok, detail):
        return dict(name=name, ok=bool(ok), detail=detail)

    limited = f" (skipped: --limit {args.limit})" if args.limit else ""
    d = (R.formula_filter_only - R.incumbent).values
    asserts = [
        assert_eq("A1_formula_filter_never_loses_mrr_per_molecule", (d >= -1e-12).all(),
                  f"min per-molecule delta {d.min():.3e}, {int((d < -1e-12).sum())} molecules worse, "
                  f"mean delta {d.mean():+.4f}"),
        assert_eq("A2_formula_filter_never_loses_hit25",
                  bool(((R.formula_filter_only > 0) == (R.incumbent > 0)).all()),
                  f"hit@25 identical before and after filtering for all {len(R)} (mask, molecule) rows"),
        assert_eq("A3_formula_filter_never_drops_the_truth",
                  bool((R.loc[R.truth_in_incumbent25 == 1, "truth_retained_by_filter"] == 1).all()),
                  f"{int((R.truth_in_incumbent25 == 1).sum())} rows had the truth in the incumbent top-25, "
                  "all retained"),
        assert_eq("A4_truth_formula_equals_target_formula",
                  bool((R.loc[R.truth_in_universe == 1, "truth_formula_matches"] == 1).all()) or bool(args.limit),
                  "every published truth row carries the formula computed from the truth structure"
                  f" ({int(R.truth_formula_matches.sum())}/{int(R.truth_in_universe.sum())} rows that have a truth row)"
                  f"{limited}"),
        assert_eq("A5_truth_in_universe_matches_mask",
                  bool(args.limit) or bool(
                      (R.loc[R["mask"] == "lib", "truth_in_universe"] == 1).all()
                      and (R.loc[R["mask"] == "nospec", "truth_in_universe"] == 1).all()
                      and int(R.loc[R["mask"] == "dbdrop", "truth_in_universe"].sum()) == 99),
                  f"lib {int(R.loc[R['mask'] == 'lib', 'truth_in_universe'].sum())}/{int((R['mask'] == 'lib').sum())}, "
                  f"nospec {int(R.loc[R['mask'] == 'nospec', 'truth_in_universe'].sum())}/{int((R['mask'] == 'nospec').sum())}, "
                  f"dbdrop {int(R.loc[R['mask'] == 'dbdrop', 'truth_in_universe'].sum())}/{int((R['mask'] == 'dbdrop').sum())}"
                  f" (the benchmark's own generation reach){limited}"),
        assert_eq("A6_published_incumbent_reproduced",
                  bool(args.limit) or all(abs(per_mask[m]["mrr25_incumbent"] - v) < 5e-7 for m, v in
                                          {"lib": 0.98, "nospec": 0.9883076923076923,
                                           "dbdrop": 0.3605333333333333}.items()),
                  "recomputed MRR@25 equals results_main_channel.json `pop mu=0.15 top60`"
                  f" (lib {per_mask['lib']['mrr25_incumbent']:.6f}, nospec "
                  f"{per_mask['nospec']['mrr25_incumbent']:.6f}, dbdrop {per_mask['dbdrop']['mrr25_incumbent']:.6f})"
                  + limited),
        assert_eq("A7_query_spectra_match_panel_counts",
                  (n_spec_ok == len(molecules)) or bool(args.limit),
                  f"{sum(n_spec_mapped.values())} spectra over {len(molecules)} molecules; per-molecule count equals"
                  f" panel.n_spectra for {n_spec_ok}/{len(molecules)}{limited}"),
        assert_eq("A8_formula_filter_plus_backfill_is_free",
                  bool(((R.formula_filter_backfill - R.formula_filter_only) == 0).all()),
                  f"refilling the dropped slots from the next same-formula candidates in incumbent order changes"
                  f" MRR@25 in 0/{len(R)} rows (mean list length {R.n_backfill.mean():.2f})"),
    ]
    log("assertions:")
    for a in asserts:
        log(f"  {'PASS' if a['ok'] else 'FAIL'}  {a['name']}: {a['detail']}")

    out = dict(
        meta=dict(
            generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
            panel="ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark",
            n_molecules=len(molecules), masks=MASKS, k=K, mu=MU, topn=TOPN,
            incumbent_variant="pop mu=0.15 top60 (results_main_channel.json)",
            frag_scorer="frag_rescore.py DEFAULT_CFG (w2=0.6, linear intensity, 0.005 Da, H shifts -2..+3)",
            target_formula_source="RDKit CalcMolFormula on the truth's own structure (work/cache/train_structs.parquet)",
            structure_coverage_keys=f"{len(set(key2smi) & need)}/{len(need)}",
            numba=bool(fr.HAVE_NUMBA),
            commands=[f"python analysis/formula_eval/formula_eval.py"
                      + (" --rebuild" if args.rebuild else "") + (f" --limit {args.limit}" if args.limit else "")],
        ),
        per_mask=per_mask,
        overall=overall,
        assertions=asserts,
    )
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    # --- console table --------------------------------------------------------------------------------------
    hdr = f"{'mask':8s} {'n':>4s} {'MRR inc':>8s} {'MRR filt':>8s} {'MRR univ':>8s} {'top1 inc':>8s} " \
          f"{'top1 filt':>9s} {'top1 univ':>9s} {'uni med':>7s} {'uni mean':>8s} {'truth':>6s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for m in MASKS + ["overall"]:
        s = per_mask[m] if m != "overall" else overall
        print(f"{m:8s} {s['n_molecules']:4d} {s['mrr25_incumbent']:8.4f} {s['mrr25_formula_filter_only']:8.4f} "
              f"{s['mrr25_formula_universe_ranked']:8.4f} {s['top1_incumbent']:8.3f} "
              f"{s['top1_formula_filter_only']:9.3f} {s['top1_formula_universe_ranked']:9.3f} "
              f"{s['universe_median']:7.1f} {s['universe_mean']:8.1f} {s['truth_in_universe']:6.3f}")
    log("wrote results.json, per_molecule.csv")
    log("reproduce with: python analysis/formula_eval/formula_eval.py" + (" --rebuild" if args.rebuild else ""))
    if not all(a["ok"] for a in asserts):
        log("ASSERTION FAILURE")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
