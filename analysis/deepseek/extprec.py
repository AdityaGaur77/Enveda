"""External-library direct-hit precision per cosine band (extlib2 / Source C of Stage 7).

Question: when `_apex_extlib_overlay` matches a test spectrum against an external library spectrum,
how often is the matched structure the truth, as a function of the best cosine? Then: which
EXTLIB_TAU (and tier-2 band) maximises expected gain at rank 1, given our own rank 1 is right 44% of the time?

Everything below is copied from `kaggle/a511-nist/casmi26-a511-nist.ipynb`, cell 27
(function `_apex_extlib_overlay`), Source C only (`extlib2`, the nakhun casmi26-extlib2 layout), because
that is the library this task names. Sources A (GNPS rebuild) and B (MassBank harmonized) are other input
folders and are out of scope here.

COPIED LINES (cell 27, line numbers of the extracted cell `analysis/deepseek/_stage7_cell_27.py`):

  L222-232  query peak processing
      m = np.asarray(r.ms2_mzs, dtype=np.float64)
      it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
      prec = float(r.precursor_mz)
      mode = 1 if 'pos' in str(getattr(r, 'ionization_mode', 'positive')).lower() else -1
      adduct = str(getattr(r, 'adduct', ''))
      ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
      m, it = m[ok], it[ok]
      o = np.argsort(m)
      m, it = m[o], it[o]
      delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)
      nm = prec - delta

  L224/L231  ADDUCT_DELTA table (L188-200) and the fallback delta 1.007276 * mode

  L353-373  Source C reference loading (per-row: filter peaks (mz>0)&(it>0), drop <3 peaks,
            sort by mz), column choice normalized_smiles/ionization_mode/precursor_mz/exact_mass

  L390-414  calc_cosine  (sqrt intensities, L2-normalise both, |dmz| <= 0.015 Da, greedy
            one-to-one matching in descending product order, returns (sum of products, n_matched))

  L416-422  TAU = EXTLIB_TAU (0.80), TIER2_TAU = EXTLIB_TIER2_TAU (0.72), K_PEAKS = EXTLIB_K (4),
            MAX_PPM = EXTLIB_MAX_PPM (15.0)

  L451-453  precursor search:  tol = q_prec * 10e-6 + 0.002  (EXTLIB_CROSS_ADDUCT is False by default,
            so the index is sorted on precursor_mz, ref[1], L385-388)

  L455-462  per reference: same ionization mode, calc_cosine, keep the max cosine with n_matched >= K_PEAKS

  L465-467  mass gate: exact MW of the hit SMILES vs q_nm, reject if > MAX_PPM ppm

  L469-471  key: _to_k14 (L168-177) = TautomerEnumerator().Canonicalize -> InChIKey[:14]  (note: NO
            RemoveStereochemistry; the scorer DOES strip stereo - see analysis/deepseek/audits1130.md §2.
            We therefore score correctness with the scorer key and also record the Stage-7 key.)

  L442-463  the best match is taken over ALL spectra of the molecule (queries[mid] is a list), so the
            per-molecule cosine is the max over its spectra. That is what this script reproduces.

Dropped per rule: library rows whose `source` contains 'NIST' (3359 rows, all GNPS2:GNPS-NIST14-MATCHES).
Also skipped: the L435-437 short-circuit `lib_max >= LIB_TAU (0.90)` - it needs `frozen_candidate_evidence.parquet`
from the Kaggle working dir, which does not exist offline.

Variants (task step 4):
  base   - exactly Stage 7.
  floor  - drop peaks < 1% of the base peak on BOTH sides before the cosine.
  linear - intensities without sqrt (Stage 7 always takes sqrt, so this is the informative contrast; the
           requested "sqrt variant" IS the base variant and is reported as such).

Run:  py -3.14 -X utf8 analysis/deepseek/extprec.py [--n 3000] [--seed 0]
Out:  analysis/deepseek/extprec_rows.csv, extprec_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = r"C:/Users/adity/Downloads/Enveda"
OUT = os.path.join(ROOT, "analysis", "deepseek")
TRAIN = os.path.join(ROOT, "data", "train.parquet")
EXTLIB = os.path.join(ROOT, "ext", "extlib2")
SPLIT = os.path.join(ROOT, "ext", "sanpier__casmi-spectrum-model-v1", "molecules.parquet")

ADDUCT_DELTA = {
    '[M+H]+': 1.007276,
    '[M-H]-': -1.007276,
    '[M+Na]+': 22.989218,
    '[M+K]+': 38.963158,
    '[M+NH4]+': 18.033823,
    '[M+CH2O2-H]-': 44.998201,
    '[M+HCOO]-': 44.998201,
    '[M+CHO2]-': 44.998201,
    '[M+Cl]-': 34.969402,
    '[M-H2O+H]+': -17.003289,
    '[M+CH3COO]-': 59.013851,
}
TOL_D = 0.015        # calc_cosine tol (Da)
K_PEAKS = 4          # EXTLIB_K default
MAX_PPM = 15.0       # EXTLIB_MAX_PPM default
BANDS = [(0.90, 1.01, "[0.90,1]"), (0.80, 0.90, "[0.80,0.90)"), (0.78, 0.80, "[0.78,0.80)"),
         (0.75, 0.78, "[0.75,0.78)"), (0.72, 0.75, "[0.72,0.75)"), (0.65, 0.72, "[0.65,0.72)")]


# ---------------------------------------------------------------- keys
def make_keys():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    te = rdMolStandardize.TautomerEnumerator()
    cache_scorer, cache_s7 = {}, {}

    def scorer_key(smi):
        """The competition scorer: parse -> RemoveStereochemistry -> TautomerEnumerator -> InChIKey[:14]."""
        if smi not in cache_scorer:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    cache_scorer[smi] = ''
                else:
                    Chem.RemoveStereochemistry(mol)
                    cache_scorer[smi] = Chem.MolToInchiKey(te.Canonicalize(mol))[:14]
            except Exception:
                cache_scorer[smi] = ''
        return cache_scorer[smi]

    def stage7_key(smi):
        """Stage 7 `_to_k14`, cell 27 L168-177, verbatim (no stereo strip)."""
        if smi not in cache_s7:
            try:
                mol = Chem.MolFromSmiles(smi)
                cache_s7[smi] = Chem.MolToInchiKey(te.Canonicalize(mol))[:14] if mol is not None else ''
            except Exception:
                cache_s7[smi] = ''
        return cache_s7[smi]

    def exact_mw(smi):
        from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
        try:
            mol = Chem.MolFromSmiles(smi)
            return float(CalcExactMolWt(mol)) if mol is not None else None
        except Exception:
            return None

    return scorer_key, stage7_key, exact_mw


# ---------------------------------------------------------------- library
def load_extlib():
    meta = pd.read_parquet(os.path.join(EXTLIB, "ext2_meta.parquet"))
    n0 = len(meta)
    nist = meta["source"].astype(str).str.contains("NIST", case=False, na=False)   # rule: drop NIST rows
    meta = meta[~nist].reset_index(drop=False)            # keep original row index for the flat arrays
    offsets = np.load(os.path.join(EXTLIB, "ext2_offsets.npy"))
    mz_flat = np.load(os.path.join(EXTLIB, "ext2_mz_flat.npy"))
    in_flat = np.load(os.path.join(EXTLIB, "ext2_in_flat.npy"))

    smis = meta["normalized_smiles"].astype(str)
    raw = meta["inchikey14"].astype(str)
    uniq_smi = pd.unique(smis.values)
    raw_of = dict(zip(smis.values, raw.values))

    pos = meta["ionization_mode"].astype(str).str.lower().str.contains("pos").values   # L355
    ref_mode = np.where(pos, 1, -1).astype(np.int8)
    ref_prec = meta["precursor_mz"].astype(float).values
    idx = meta["index"].values
    st = offsets[idx].astype(np.int64)
    en = offsets[idx + 1].astype(np.int64)
    ref_smi = smis.values
    order = np.argsort(ref_prec, kind='stable')          # L385-388, sort_idx = 1 (precursor)
    print(f"[extlib] rows kept {len(meta)} of {n0} (NIST dropped {int(nist.sum())}); "
          f"distinct structures {len(uniq_smi)}", flush=True)
    return dict(mode=ref_mode[order], prec=ref_prec[order], st=st[order], en=en[order],
                smi=ref_smi[order], mz=mz_flat, it=in_flat, order=order,
                uniq_smi=uniq_smi, raw_keyset=set(raw.values), rawmap=raw_of)


def build_lib_keyset(refs, query_raw, scorer_key):
    """Scorer-canonical key set of the library structures that can possibly equal a query structure.

    The library's stored `inchikey14` is a raw key. Canonicalising all 62k structures costs ~1.5 h of RDKit, so
    only structures whose raw key is one of the query molecule's raw keys are canonicalised. This is exact for
    every hit whose raw key equals the query's raw key, and misses only cross-raw-key tautomer merges
    (measured in analysis/deepseek/audits1130.md §2 at ~1 in 8,000 structures)."""
    sub = [s for s in refs["uniq_smi"] if refs["rawmap"].get(s, "") in query_raw]
    keys = {scorer_key(s) for s in sub}
    keys.discard("")
    print(f"[extlib] library structures canonicalised {len(sub)} -> {len(keys)} scorer keys", flush=True)
    return keys


def ref_peaks(refs, k, floor_frac=0.0):
    """L364-372: filter (mz>0)&(it>0), drop <3 peaks, sort by mz.  Optional 1%-of-base-peak floor."""
    mz = refs["mz"][refs["st"][k]:refs["en"][k]]
    it = refs["it"][refs["st"][k]:refs["en"][k]]
    mask = (mz > 0) & (it > 0)
    mz, it = mz[mask], it[mask]
    if len(mz) < 3:
        return None
    if floor_frac > 0.0:
        keep = it >= floor_frac * it.max()
        if keep.sum() < 3:
            return None
        mz, it = mz[keep], it[keep]
    o = np.argsort(mz)
    return mz[o], it[o]


# ---------------------------------------------------------------- cosine
def calc_cosine(qm, qi, rm, ri, sqrt_int=True):
    """L390-414, verbatim except the intensity transform switch (`sqrt_int`) used for the step-4 variants."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    if not sqrt_int:
        qa, ra = qi, ri
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - TOL_D, 'left')
    j1 = np.searchsorted(rm, qm + TOL_D, 'right')
    pairs = [
        (qa[i] * ra[j], i, j)
        for i in range(len(qm))
        for j in range(j0[i], j1[i])
    ]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += p
        n += 1
    return float(s), n


# ---------------------------------------------------------------- queries
def load_queries(keys, scorer_key, stage7_key, exact_mw):
    cols = ["inchikey14", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "num_peaks"]
    t = pq.read_table(TRAIN, columns=cols,
                      filters=[("ingest_lib", "=", "enveda-180"), ("inchikey14", "in", list(keys))]).to_pandas()
    mols = []
    for ik, sp in t.groupby("inchikey14", sort=False):
        smi = str(sp.normalized_smiles.iloc[0])
        spectra = []
        for r in sp.itertuples(index=False):
            m = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            prec = float(r.precursor_mz)
            mode = 1 if 'pos' in str(getattr(r, 'ionization_mode', 'positive')).lower() else -1
            adduct = str(getattr(r, 'adduct', ''))
            ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
            m, it = m[ok], it[ok]
            o = np.argsort(m)
            m, it = m[o], it[o]
            delta = ADDUCT_DELTA.get(adduct, 1.007276 * mode)
            spectra.append(dict(mz=m, it=it, prec=prec, mode=mode, adduct=adduct, nm=prec - delta,
                                fallback=adduct not in ADDUCT_DELTA))
        mols.append(dict(ik=ik, smi=smi, truth=scorer_key(smi), truth_s7=stage7_key(smi),
                         mw=exact_mw(smi), spectra=spectra))
    return mols


def run(mols, refs, sqrt_int=True, floor_frac=0.0, cap_spectra=48):
    out = []
    t0 = time.time()
    for j, mol in enumerate(mols):
        best = (0.0, 0, None, None, 0.0, None)      # cos, n_matched, ref index, ref smiles, q_nm, adduct
        reject = (0.0, None, None, None)            # best cosine among mass-gate rejects
        for q in mol["spectra"][:cap_spectra]:
            qm, qi, q_prec, q_mode = q["mz"], q["it"], q["prec"], q["mode"]
            tol = q_prec * 10e-6 + 0.002                                # L451
            lo = np.searchsorted(refs["prec"], q_prec - tol, 'left')
            hi = np.searchsorted(refs["prec"], q_prec + tol, 'right')
            if hi <= lo:
                continue
            cand = np.arange(lo, hi)
            cand = cand[refs["mode"][cand] == q_mode]                   # L456
            if not len(cand):
                continue
            # optional 1% base-peak floor on the query side (variant)
            if floor_frac > 0.0:
                keep = qi >= floor_frac * qi.max()
                qmu, qiu = qm[keep], qi[keep]
            else:
                qmu, qiu = qm, qi
            for k in cand:
                pk = ref_peaks(refs, k, floor_frac)
                if pk is None:
                    continue
                cos, nm = calc_cosine(qmu, qiu, pk[0], pk[1], sqrt_int=sqrt_int)
                if nm >= K_PEAKS and cos > best[0]:
                    best = (cos, nm, int(k), refs["smi"][k], q["nm"], q["adduct"])
        # mass gate on the best match only (L465-467)
        cos, nm, k, hsmi, qnm, adduct = best
        mass_pass, ppm, hit_scorer, hit_s7, mw = None, None, '', '', None
        if hsmi is not None:
            hit_scorer = mk_scorer(hsmi)
            hit_s7 = mk_s7(hsmi)
            mw = mk_mw(hsmi)
            if mw is not None and qnm is not None and qnm > 0:
                ppm = (mw - qnm) / qnm * 1e6
                mass_pass = abs(ppm) <= MAX_PPM
        out.append(dict(ik=mol["ik"], truth=mol["truth"], truth_s7=mol["truth_s7"],
                        n_spectra=len(mol["spectra"]), fallback_adduct=any(s["fallback"] for s in mol["spectra"]),
                        best_cos=cos, n_matched=nm, hit_smi=hsmi if hsmi else '',
                        hit_key=hit_scorer, hit_key_s7=hit_s7, hit_mw=mw, q_nm=qnm, q_adduct=adduct,
                        mass_ppm=ppm, mass_pass=mass_pass,
                        correct=bool(mass_pass and hit_scorer and hit_scorer == mol["truth"])))
        if (j + 1) % 250 == 0:
            print(f"  {j+1}/{len(mols)} mols, {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(out)


mk_scorer = mk_s7 = mk_mw = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. 'ext' for a larger sample)")
    a = ap.parse_args()
    tag = (a.tag + "_") if a.tag else ""
    t0 = time.time()

    global mk_scorer, mk_s7, mk_mw
    mk_scorer, mk_s7, mk_mw = make_keys()

    # molecule population: enveda-180 (timsTOF) structures
    pop = pq.read_table(TRAIN, columns=["inchikey14"], filters=[("ingest_lib", "=", "enveda-180")]).to_pandas()
    keys = np.array(sorted(pop.inchikey14.dropna().unique()), dtype=object)
    print(f"[queries] enveda-180 structures {len(keys)}", flush=True)
    np.random.default_rng(a.seed).shuffle(keys)
    sel = keys[:a.n]

    mo = pd.read_parquet(SPLIT, columns=["key", "split"])
    hold = set(mo.key[mo.split == "validation"].astype(str))
    print(f"[split] sanpier validation keys {len(hold)}", flush=True)

    mols = load_queries(sel, mk_scorer, mk_s7, mk_mw)
    print(f"[queries] loaded {len(mols)} molecules, {sum(len(m['spectra']) for m in mols)} spectra, "
          f"{time.time()-t0:.0f}s", flush=True)

    refs = load_extlib()
    query_raw = set(m["ik"] for m in mols)
    refs["lib_keyset"] = build_lib_keyset(refs, query_raw, mk_scorer)
    print(f"[extlib] done {time.time()-t0:.0f}s", flush=True)

    res = {}
    for name, kw in [("base", dict(sqrt_int=True, floor_frac=0.0)),
                     ("floor", dict(sqrt_int=True, floor_frac=0.01)),
                     ("linear", dict(sqrt_int=False, floor_frac=0.0))]:
        print(f"[run] variant {name}", flush=True)
        df = run(mols, refs, **kw)
        df["val_split"] = df.ik.isin(hold)
        df["truth_in_lib"] = df.truth.isin(refs["lib_keyset"]) & (df.truth != "")
        df["truth_in_lib_raw"] = df.ik.isin(refs["raw_keyset"])
        res[name] = df
        df.to_csv(os.path.join(OUT, f"extprec_rows_{tag}{name}.csv"), index=False)
        print(f"[run] {name} done {time.time()-t0:.0f}s", flush=True)

    summary = {}
    for name, df in res.items():
        summary[name] = bands(df)
    json.dump(summary, open(os.path.join(OUT, f"extprec_summary_{tag.rstrip('_')}.json") if tag else
                            os.path.join(OUT, "extprec_summary.json"), "w"), indent=1)
    print(json.dumps({k: {b: v["row"] for b, v in s["bands"].items()} for k, s in summary.items()}, indent=1)[:4000])


def bands(df):
    """Per-band table on a rows frame: n hits (mass gate passed), n correct, precision, plus denominators."""
    out = dict(bands={}, n_mol=len(df), n_hit=int(df.mass_pass.fillna(False).sum()),
               n_correct=int(df.correct.sum()), truth_in_lib=float(df.truth_in_lib.mean()),
               truth_in_lib_raw=float(df.truth_in_lib_raw.mean()),
               n_val=int(df.val_split.sum()),
               val_truth_in_lib=float(df[df.val_split].truth_in_lib.mean()) if df.val_split.any() else 0.0)
    hp = df[df.mass_pass.fillna(False)]
    for lo, hi, lab in BANDS:
        b = hp[(hp.best_cos >= lo) & (hp.best_cos < hi)]
        bv = b[b.val_split]
        out["bands"][lab] = dict(
            row=dict(n=len(b), correct=int(b.correct.sum()),
                     prec=round(float(b.correct.mean()), 4) if len(b) else None,
                     mol_share=round(len(b) / len(df), 4),
                     truth_in_lib=round(float(b.truth_in_lib.mean()), 3) if len(b) else None,
                     s7_key_differs=round(float((b.hit_key_s7 != b.hit_key).mean()), 3) if len(b) else None),
            val=dict(n=len(bv), correct=int(bv.correct.sum()),
                     prec=round(float(bv.correct.mean()), 4) if len(bv) else None))
    rej = hp[hp.correct == False] if len(hp) else hp
    rej = rej[rej.best_cos > 0]
    out["mass_rejected"] = dict(n=int(len(df[(df.hit_smi != '') & (df.mass_pass == False)])),
                                cos_med=round(float(rej.best_cos.median()), 3) if len(rej) else None)
    return out


if __name__ == "__main__":
    main()
