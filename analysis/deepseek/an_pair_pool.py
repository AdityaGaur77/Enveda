"""AN-PAIR step 2: replay the deployed retrieval and store the full AN-PAIR feature block for the bench pool.

Same retrieval as `an_ret_candidates.py` (library_raw_edges at tau 0.15, top_m 100, collapse like
select_library_edges, drop the query's own structure raw and tautomer re-keyed, keep the top 100 by
modified cosine) but with the pair features from `an_pair_feats.py`, so the trained re-ranker can be
applied without rebuilding any spectrum at bench time.

Run: py -3.14 -X utf8 analysis\\deepseek\\an_pair_pool.py --train data/train.parquet ^
        --out an_pair_pool_warm.parquet --nb analog_deployed_neighbors.parquet
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE))

from an_ret_candidates import (nnet_ns, entropy_similarity, neutral_loss_cosine,  # noqa: E402
                              peak_overlap)
import an_pair_feats as pf  # noqa: E402
from an_pair_train import taut_key  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(HERE.parents[1] / "data" / "train.parquet"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--nb", default="")
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ns = nnet_ns()
    ns["_NNET_MIN_FREE_GB"] = 0.3
    t0 = time.time()
    library, structures = ns["load_library"](Path(args.train))
    print("library", {a: int(len(library[a]["prec"])) for a in library}, "structures", len(structures),
          round(time.time() - t0, 1), "s", flush=True)

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    if args.limit:
        pop = pop.iloc[:args.limit]
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    test = sp.drop(columns=["inchikey14"])
    allowed = set(pop.key.astype(str))
    spectra = ns["build_spectra"](test, allowed)
    print("query spectra", len(spectra), "of", len(allowed), round(time.time() - t0, 1), "s", flush=True)

    raw = ns["library_raw_edges"](spectra, library, tau=args.tau)
    print("raw edges", len(raw), round(time.time() - t0, 1), "s", flush=True)

    best = {}
    for q, ik, adduct, cosine, matches, qprec, lprec, *_ in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
        old = best.get((q, ik))
        if old is None or cosine > old[0]:
            best[(q, ik)] = (float(cosine), int(matches), adduct, float(qprec), float(lprec))
    per = {}
    for (q, ik), v in best.items():
        per.setdefault(q, []).append((ik,) + v)

    pos = {a: {str(k): i for i, k in enumerate(library[a]["ik"])} for a in library}
    san = {str(r.key): str(getattr(r, "sanpier_key", "")) for r in pop.itertuples(index=False)}
    rows = []
    n_truth = 0
    t_feat = 0.0
    for key, cands in per.items():
        cands.sort(key=lambda e: (-e[1], e[0]))
        kept = 0
        for ik, cos, matches, adduct, qprec, lprec in cands:
            if ik == key or ik == san.get(key, ""):
                n_truth += 1
                continue
            smiles = structures.get(ik)
            if not smiles:
                continue
            if san.get(key) and taut_key(smiles) == san[key]:
                n_truth += 1
                continue
            j = pos[adduct].get(ik)
            qspec = spectra.get(key, {}).get(adduct)
            if j is None or qspec is None:
                continue
            lo, hi = int(library[adduct]["ptr"][j]), int(library[adduct]["ptr"][j + 1])
            lmz = library[adduct]["bins"][lo:hi] / 100.0
            lamp = library[adduct]["amp"][lo:hi]
            qmz, qamp = np.asarray(qspec[0]), np.asarray(qspec[1])
            tf = time.time()
            ent = entropy_similarity(qmz, qamp, lmz, lamp)
            nl = neutral_loss_cosine(qmz, qamp, qprec, lmz, lamp, lprec)
            jac = peak_overlap(qmz, lmz)
            f = pf.finalize(pf.pair_features(qmz, qamp, qprec, lmz, lamp, lprec, cos, matches),
                            ent, nl, jac)
            t_feat += time.time() - tf
            row = dict(f)
            row.update(dict(key=key, libkey=ik, adduct=adduct, modcos=cos, matches=matches,
                            prank=kept + 1, strict=bool(cos >= 0.6 - 1e-9),
                            qprec=qprec, lprec=lprec, smiles=str(smiles)))
            rows.append(row)
            kept += 1
            if kept >= args.pool:
                break

    df = pd.DataFrame(rows)
    df.to_parquet(WORK / args.out, index=False)
    print("rows", len(df), "queries", df.key.nunique(), "truth rows dropped", n_truth, "cand/query",
          df.groupby("key").size().describe().round(1).to_dict())
    print("feature secs total", round(t_feat, 1), "per candidate ms",
          round(1000 * t_feat / max(len(df), 1), 2),
          "per query s", round(t_feat / max(df.key.nunique(), 1), 3))
    print("wall", round(time.time() - t0, 1), "s ->", WORK / args.out)

    if args.nb:
        ref = pd.read_parquet(WORK / args.nb)
        dep = df[df.strict].copy()
        dep["drank"] = dep.groupby("key").modcos.rank(ascending=False, method="first").astype(int)
        mine = dep[dep.drank <= 5].set_index(["key", "drank"])
        keys = set(df.key.astype(str))
        ref = ref[ref.key.astype(str).isin(keys)]
        bad = miss = 0
        for r in ref.itertuples(index=False):
            try:
                m = mine.loc[(str(r.key), int(r.prank))]
            except KeyError:
                miss += 1
                continue
            if str(m.libkey) != str(r.libkey) or abs(float(m.modcos) - float(r.modcos)) > 1e-5:
                bad += 1
        print(f"control check: {bad} mismatched, {miss} missing of {len(ref)} deployed anchors "
              f"over {len(keys)} replayed queries")


if __name__ == "__main__":
    main()
