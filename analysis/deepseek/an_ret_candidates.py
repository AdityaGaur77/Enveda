"""AN-RET step 1: the deployed top-100 retrieved library neighbours, with alternative similarities.

Replays the deployed retrieval (same notebook cell: `load_library` + `build_spectra` + `library_raw_edges`,
tau 0.6, top_m 100), collapses to one row per (query, structure) exactly like `select_library_edges`, drops the
query's own structure (raw InChIKey-14 plus the canonical tautomer key, as `analog_deployed.py` does), keeps the
top 100 by modified cosine, and adds for each candidate:

    ent   spectral entropy similarity   (merged-spectrum entropy on 1 %-cleaned linear intensities)
    nl    neutral-loss cosine           (precursor - m/z axis)
    jac   peak-count overlap            (Jaccard of 0.01 Da bins)

Output: work/an_ret_candidates_{warm,cold}.parquet, one row per candidate:
    key, libkey, adduct, modcos, matches, prank, qprec, lprec, ent, nl, jac, smiles

Run: py -3.14 -X utf8 analysis/deepseek/an_ret_candidates.py --train data/train.parquet \
        --out an_ret_candidates_warm.parquet --nb analog_deployed_neighbors.parquet
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
NB = ROOT / "kaggle/p514-analog/casmi26-p514-analog.ipynb"
TOL = 0.0101
TWO_LN2 = 2.0 * np.log(2.0)
MIN_REL = 0.01


def nnet_ns():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    ns = {"__name__": "nnet_cell"}
    exec(compile(cell.split("\ndef run(")[0], "<nnet-cell>", "exec"), ns)
    return ns


def _match(a, b, tol=TOL):
    """Greedy one-to-one index pairs between two sorted ascending m/z arrays."""
    i = j = 0
    pairs = []
    na, nb = len(a), len(b)
    while i < na and j < nb:
        d = a[i] - b[j]
        if d < -tol:
            i += 1
        elif d > tol:
            j += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return pairs


def _clean(amp):
    """Linear intensities from the stored sqrt+L2 amps, 1 % of base peak kept, normalised to sum 1."""
    v = np.asarray(amp, np.float64) ** 2
    if v.sum() <= 0:
        return v
    v = v / v.max()
    v[v < MIN_REL] = 0.0
    s = v.sum()
    return v / s if s > 0 else v


def entropy_similarity(qmz, qamp, lmz, lamp):
    """Spectral entropy similarity: 1 - (2*H_mixed - H_query - H_library) / ln 4."""
    q = _clean(qamp)
    l = _clean(lamp)
    if q.sum() <= 0 or l.sum() <= 0:
        return 0.0
    hq = float(-(q[q > 0] * np.log(q[q > 0])).sum())
    hl = float(-(l[l > 0] * np.log(l[l > 0])).sum())
    pairs = _match(np.asarray(qmz), np.asarray(lmz))
    uq = set(i for i, _ in pairs)
    ul = set(j for _, j in pairs)
    mixed = [(q[i] + l[j]) / 2.0 for i, j in pairs]
    mixed.extend(q[i] / 2.0 for i in range(len(q)) if i not in uq)
    mixed.extend(l[j] / 2.0 for j in range(len(l)) if j not in ul)
    m = np.asarray(mixed)
    m = m[m > 0]
    m /= m.sum()
    hm = float(-(m * np.log(m)).sum())
    sim = 1.0 - (2.0 * hm - hq - hl) / TWO_LN2
    return float(min(1.0, max(0.0, sim)))


def neutral_loss_cosine(qmz, qamp, qprec, lmz, lamp, lprec):
    """Cosine on the neutral-loss axis (precursor - peak), matched at 0.0101 Da."""
    ql = np.asarray(qprec, np.float64) - np.asarray(qmz, np.float64)
    ll = np.asarray(lprec, np.float64) - np.asarray(lmz, np.float64)
    qw = np.asarray(qamp, np.float64)
    lw = np.asarray(lamp, np.float64)
    kq, kl = ql > 0, ll > 0
    ql, qw, ll, lw = ql[kq], qw[kq], ll[kl], lw[kl]
    if not len(ql) or not len(ll):
        return 0.0
    order = np.argsort(ql)
    ql, qw = ql[order], qw[order]
    order = np.argsort(ll)
    ll, lw = ll[order], lw[order]
    num = 0.0
    for i, j in _match(ql, ll):
        num += float(qw[i] * lw[j])
    den = float(np.sqrt((qw * qw).sum() * (lw * lw).sum()))
    return float(min(1.0, num / den)) if den > 0 else 0.0


def peak_overlap(qmz, lmz):
    """Jaccard of 0.01 Da bins."""
    a, b = np.asarray(qmz, np.float64), np.asarray(lmz, np.float64)
    if not len(a) or not len(b):
        return 0.0
    m = len(_match(a, b))
    union = len(a) + len(b) - m
    return float(m / union) if union else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--tau", type=float, default=0.15,
                    help="exact modified-cosine floor for the wide pool (deployed gate stays cos>=0.6)")
    ap.add_argument("--nb", default="")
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

    # collapse to one row per (query, structure) exactly like select_library_edges: best cosine, first adduct on ties
    best = {}
    for q, ik, adduct, cosine, matches, qprec, lprec, *_ in sorted(raw, key=lambda e: (e[0], e[1], e[2])):
        old = best.get((q, ik))
        if old is None or cosine > old[0]:
            best[(q, ik)] = (float(cosine), int(matches), adduct, float(qprec), float(lprec))
    per = {}
    for (q, ik), v in best.items():
        per.setdefault(q, []).append((ik,) + v)

    # canonical re-key, same rule as analog_deployed.py (the cold/warm truth must never vote)
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    _T = {}

    def taut_key(smi):
        if smi in _T:
            return _T[smi]
        try:
            m = Chem.MolFromSmiles(str(smi))
            Chem.RemoveStereochemistry(m)
            m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
            out = Chem.MolToInchiKey(m)[:14]
        except Exception:
            out = ""
        _T[smi] = out
        return out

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
            if j is None:
                continue
            qspec = spectra.get(key, {}).get(adduct)
            if qspec is None:
                continue
            lo, hi = int(library[adduct]["ptr"][j]), int(library[adduct]["ptr"][j + 1])
            lmz = library[adduct]["bins"][lo:hi] / 100.0
            lamp = library[adduct]["amp"][lo:hi]
            qmz, qamp = np.asarray(qspec[0]), np.asarray(qspec[1])
            tf = time.time()
            rows.append(dict(key=key, libkey=ik, adduct=adduct, modcos=cos, matches=matches,
                             prank=kept + 1, strict=bool(cos >= 0.6 - 1e-9),
                             qprec=qprec, lprec=lprec, smiles=str(smiles),
                             ent=entropy_similarity(qmz, qamp, lmz, lamp),
                             nl=neutral_loss_cosine(qmz, qamp, qprec, lmz, lamp, lprec),
                             jac=peak_overlap(qmz, lmz)))
            t_feat += time.time() - tf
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
    print("feature quantiles")
    print(df[["modcos", "ent", "nl", "jac"]].quantile([.1, .5, .9]).round(3).to_string())
    print("top-5 (modcos order) means", df[df.prank <= 5][["modcos", "ent", "nl", "jac"]].mean().round(3).to_dict())
    print("wall", round(time.time() - t0, 1), "s ->", WORK / args.out)

    if args.nb:
        ref = pd.read_parquet(WORK / args.nb)
        dep = df[df.strict].copy()
        dep["drank"] = dep.groupby("key").modcos.rank(ascending=False, method="first").astype(int)
        mine = dep[dep.drank <= 5].set_index(["key", "drank"])
        keys = set(df.key.astype(str))
        ref = ref[ref.key.astype(str).isin(keys)]
        bad, miss, shown = 0, 0, 0
        for r in ref.itertuples(index=False):
            try:
                m = mine.loc[(str(r.key), int(r.prank))]
            except KeyError:
                miss += 1
                continue
            if str(m.libkey) != str(r.libkey) or abs(float(m.modcos) - float(r.modcos)) > 1e-5:
                bad += 1
                if shown < 5:
                    print("  mismatch", r.key, r.prank, r.libkey, round(float(r.modcos), 4), "->",
                          m.libkey, round(float(m.modcos), 4))
                    shown += 1
        print(f"control check: {bad} mismatched, {miss} missing of {len(ref)} deployed anchors "
              f"over {len(keys)} replayed queries")


if __name__ == "__main__":
    main()
