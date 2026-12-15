"""AN_XADD: directed, same-polarity cross-adduct anchors on the frozen big_depth bench.

The query representation is exactly the shipped analogue cell's [M+H]+/[M-H]- representation.
The library adds only the monomer ion forms in analysis/adduct_recover.py.  For every native query
adduct x supported library adduct of the same polarity, the notebook's exact modified cosine compares
both direct fragments and neutral losses (a_prec-b_prec handles the ion-form and analogue-mass shift).

Three pre-registered anchor lists are emitted:
  native: shipped same-adduct retrieval;
  all: best cross- or same-adduct edge per library structure, then the shipped cosine**4/top-5 rule;
  orphan: as all, but cross-adduct edges are admitted only for structures absent from the native library.
No weights are fit on bench truths.

Run: py -3.14 -X utf8 analysis/deepseek/an_xadd_retrieval.py --scenario warm
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
DS = ROOT / "analysis/deepseek"
WORK = DS / "work"
NATIVE = ("[M+H]+", "[M-H]-")
ADDUCTS = (
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
    "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
)
SHIFT = {
    "[M+H]+": 1.007276466, "[M+NH4]+": 18.03382555,
    "[M-H2O+H]+": 1.007276466 - 18.01056468,
    "[M-2H2O+H]+": 1.007276466 - 2 * 18.01056468,
    "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
    "[M-H]-": -1.007276466, "[M-H2O-H]-": -1.007276466 - 18.01056468,
    "[M+CH2O2-H]-": -1.007276466 + 46.00547934, "[M+Cl]-": 34.969402,
}
SCENARIOS = {
    "warm": ROOT / "data/train.parquet",
    "cold": WORK / "an_cold/train_no_enveda.parquet",
    "colder": WORK / "an_cold/train_no_enveda_pluskal.parquet",
}


def notebook_helpers():
    """Read helpers from the exact baseline notebook, not a second implementation."""
    nb = json.loads((DS / "casmi26-p514-kz.analog.ipynb").read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def library_raw_edges" in "".join(c["source"]))
    head = cell.split("\ndef run(")[0]
    ns = {"__name__": "an_xadd_nnet"}
    exec(compile(head, "<baseline-nnet-cell>", "exec"), ns)
    ns["_NNET_ADDUCTS"] = ADDUCTS
    ns["_NNET_MIN_FREE_GB"] = 0.05
    ns["_NNET_LIB_BATCH"] = 16384
    return ns


def self_test(ns):
    """A +21.981942 Da precursor/adduct shift must align equal neutral losses."""
    rt2 = np.sqrt(0.5)
    q = (np.array([100.0, 200.0]), np.array([rt2, rt2]), 500.0)
    lib = (np.array([121.981941534, 221.981941534]), np.array([rt2, rt2]), 521.981941534)
    cosine, matches = ns["modified_cosine"](q, lib)
    assert matches == 2 and abs(cosine - 1.0) < 1e-8, (cosine, matches)
    # Same-polarity routing is by ion form, not the occasionally inconsistent mode label.
    assert all(a.endswith("+") for a in ADDUCTS[:6])
    assert all(a.endswith("-") for a in ADDUCTS[6:])
    print("self-test: neutral-loss shift and polarity routing OK", flush=True)


def cross_edges(ns, spectra, library, deadline=None, tau=0.6, top_m=100, min_matches=6):
    """The baseline prefilter/exact scorer, routed over directed adduct pairs."""
    edges = []
    for qadd in NATIVE:
        queries = sorted(mid for mid in spectra if qadd in spectra[mid])
        if not queries:
            continue
        for ladd in ADDUCTS:
            if qadd[-1] != ladd[-1]:
                continue
            lib = library[ladd]
            n = len(lib["prec"])
            if not n:
                continue
            t_pair = time.time()
            sizes = np.diff(lib["ptr"])
            lrow = np.repeat(np.arange(n), sizes)
            lfrag = lib["bins"]
            lnl = np.rint((np.repeat(lib["prec"], sizes) - lfrag / 100.0) * 100).astype(np.int64)
            qb = [np.rint(np.asarray(spectra[q][qadd][0]) * 100).astype(np.int64) for q in queries]
            qn = [np.rint((spectra[q][qadd][2] - np.asarray(spectra[q][qadd][0])) * 100).astype(np.int64)
                  for q in queries]
            width = int(max(lfrag.max(initial=0), lnl.max(initial=0),
                            max((x.max(initial=0) for x in qb), default=0),
                            max((x.max(initial=0) for x in qn), default=0))) + 4
            lnl = np.clip(lnl, 0, width - 1)
            LF = ns["_nnet_sparse"](lrow, lfrag, lib["amp"], (n, width)).T.tocsr()
            LN = ns["_nnet_sparse"](lrow, lnl, lib["amp"], (n, width)).T.tocsr()
            pair_edges = 0
            for start in range(0, len(queries), 64):
                ns["_nnet_timecheck"](deadline)
                block = queries[start:start + 64]
                rf, cf, vf, rn, cn, vn = [], [], [], [], [], []
                for k, q in enumerate(block):
                    a = np.asarray(spectra[q][qadd][1])
                    for off in (-1, 0, 1):
                        rf.append(np.full(len(a), k)); cf.append(qb[start + k] + off); vf.append(a)
                    for off in (-2, -1, 0, 1, 2):
                        rn.append(np.full(len(a), k)); cn.append(np.clip(qn[start + k] + off, 0, width - 1)); vn.append(a)
                QF = ns["_nnet_sparse"](np.concatenate(rf), np.clip(np.concatenate(cf), 0, width - 1),
                                        np.concatenate(vf), (len(block), width))
                QN = ns["_nnet_sparse"](np.concatenate(rn), np.clip(np.concatenate(cn), 0, width - 1),
                                        np.concatenate(vn), (len(block), width))
                S = (QF @ LF + QN @ LN).toarray()
                for k, q in enumerate(block):
                    row = S[k]
                    idx = np.flatnonzero(row >= tau - 1e-9)
                    if len(idx) > top_m:
                        idx = idx[np.lexsort((idx, -row[idx]))[:top_m]]
                    qspec = spectra[q][qadd]
                    for j in sorted(int(x) for x in idx):
                        ns["_nnet_timecheck"](deadline)
                        sl = slice(lib["ptr"][j], lib["ptr"][j + 1])
                        lspec = (lib["bins"][sl] / 100.0, lib["amp"][sl], float(lib["prec"][j]))
                        cosine, matches = ns["modified_cosine"](qspec, lspec, deadline)
                        if matches >= min_matches and cosine >= tau:
                            edges.append((q, str(lib["ik"][j]), qadd, ladd, float(cosine), int(matches),
                                          float(qspec[2]), float(lib["prec"][j]), int(len(idx)), float(row[j])))
                            pair_edges += 1
            print("pair", qadd, "x", ladd, "library", n, "queries", len(queries),
                  "edges", pair_edges, "seconds", round(time.time() - t_pair, 1), flush=True)
    return edges


def best_per_structure(raw, allowed_ladd=None, native_keys=None, orphan_cross=False):
    best = {}
    for e in sorted(raw, key=lambda x: (x[0], x[1], x[2], x[3])):
        q, ik, qad, lad, cosine, matches, qprec, lprec, pre_n, pre_score = e
        if allowed_ladd is not None and lad not in allowed_ladd:
            continue
        if orphan_cross and lad != qad and ik in native_keys:
            continue
        old = best.get((q, ik))
        value = (float(cosine), qad, lad, int(matches), float(qprec), float(lprec))
        if old is None or cosine > old[0]:
            best[(q, ik)] = value
    per = {}
    for (q, ik), value in best.items():
        per.setdefault(q, []).append((ik,) + value)
    return {q: sorted(v, key=lambda x: (-x[1], x[0]))[:50] for q, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=tuple(SCENARIOS), default="warm")
    ap.add_argument("--self-test-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    ns = notebook_helpers()
    self_test(ns)
    if a.self_test_only:
        return
    train = SCENARIOS[a.scenario]
    if not train.is_file():
        raise FileNotFoundError(train)

    pop = pd.read_parquet(WORK / "big_depth_population.parquet").set_index("key")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    test = sp.drop(columns=["inchikey14"])
    spectra = ns["build_spectra"](test, set(pop.index.astype(str)))
    print("scenario", a.scenario, "query molecules", len(spectra), "train", train, flush=True)

    print("loading ten-adduct library", flush=True)
    library, structures = ns["load_library"](train)
    print("library groups", {x: int(len(library[x]["prec"])) for x in library},
          "structures", len(structures), "elapsed", round(time.time() - t0, 1), flush=True)
    native_keys = set()
    for ad in NATIVE:
        native_keys.update(str(x) for x in library[ad]["ik"])
    print("native structures", len(native_keys), "other-form-only structures", len(set(structures) - native_keys), flush=True)

    raw = cross_edges(ns, spectra, library)
    raw_df = pd.DataFrame(raw, columns=["key", "libkey", "qadd", "ladd", "modcos", "matches",
                                                "qprec", "lprec", "prefilter_n", "prefilter_score"])
    raw_df["qneutral"] = raw_df.qprec - raw_df.qadd.map(SHIFT)
    raw_df["lneutral"] = raw_df.lprec - raw_df.ladd.map(SHIFT)
    raw_df["delta_neutral"] = (raw_df.qneutral - raw_df.lneutral).abs()
    raw_path = WORK / ("an_xadd_raw_%s.parquet" % a.scenario)
    raw_df.to_parquet(raw_path, index=False)
    print("raw edges", len(raw_df), "->", raw_path, flush=True)

    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    key_cache = {}

    def skey(smi):
        if smi not in key_cache:
            try:
                m = Chem.MolFromSmiles(str(smi))
                Chem.RemoveStereochemistry(m)
                m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
                key_cache[smi] = Chem.MolToInchiKey(m)[:14]
            except Exception:
                key_cache[smi] = ""
        return key_cache[smi]

    arm_edges = {
        "native": best_per_structure(raw, allowed_ladd=NATIVE),
        "all": best_per_structure(raw),
        "orphan": best_per_structure(raw, native_keys=native_keys, orphan_cross=True),
    }
    rows = []
    for arm, edge_map in arm_edges.items():
        for key in pop.index.astype(str):
            san = str(pop.loc[key, "sanpier_key"])
            kept = 0
            for ik, cosine, qad, lad, matches, qprec, lprec in edge_map.get(key, []):
                smi = structures.get(ik)
                if not smi or ik == key or skey(smi) == san:
                    continue
                kept += 1
                rows.append(dict(scenario=a.scenario, arm=arm, key=key, sanpier_key=san, prank=kept,
                                 libkey=ik, modcos=float(cosine), qadd=qad, ladd=lad, matches=int(matches),
                                 qprec=qprec, lprec=lprec, qneutral=qprec - SHIFT[qad],
                                 lneutral=lprec - SHIFT[lad], delta_neutral=abs((qprec - SHIFT[qad]) -
                                                                                (lprec - SHIFT[lad])),
                                 native_library_key=ik in native_keys, smiles=smi))
                if kept >= 5:
                    break
    anchors = pd.DataFrame(rows)
    out = WORK / ("an_xadd_anchors_%s.parquet" % a.scenario)
    anchors.to_parquet(out, index=False)
    for arm in arm_edges:
        d = anchors[anchors.arm == arm]
        print("arm", arm, "anchors", len(d), "queries", d.key.nunique(), "cross", int((d.qadd != d.ladd).sum()),
              "orphan cross", int(((d.qadd != d.ladd) & ~d.native_library_key).sum()), flush=True)
    meta = dict(scenario=a.scenario, train=str(train), adducts=ADDUCTS, raw_edges=len(raw_df),
                library_groups={x: int(len(library[x]["prec"])) for x in library},
                library_structures=len(structures), native_structures=len(native_keys),
                other_form_only_structures=len(set(structures) - native_keys), wall_s=time.time() - t0)
    (WORK / ("an_xadd_retrieval_%s.json" % a.scenario)).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("anchors ->", out, "wall", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
