"""MASSCAL: train-side truth/decoy mass errors, with a molecule-held-out global correction.

Reads only Enveda timsTOF rows with the ten test adducts. A deterministic 80/20 key split fits the
centre and Gaussian width on 80% and reports them on the untouched 20%. Decoys are pool structures,
not generated structures and not NIST data. No trained model is used here.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import hashlib
import json
import math
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/masscal"
OUT.mkdir(parents=True, exist_ok=True)
TEST_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
# Exact neutral-precursor shifts (the same convention as casmi.chem.neutral_mass).
H = 1.00782503207
E = 0.00054857990
C = 12.0
N = 14.0030740048
O = 15.9949146196
H2O = 2 * H + O
SHIFT = {
    "[M+H]+": H - E,
    "[M+NH4]+": N + 4 * H - E,
    "[M-H2O+H]+": H - H2O - E,
    "[M-2H2O+H]+": H - 2 * H2O - E,
    "[M+Na]+": 22.9897692809 - E,
    "[M+K]+": 38.96370668 - E,
    "[M-H]-": -H + E,
    "[M-H2O-H]-": -H - H2O + E,
    "[M+CH2O2-H]-": C + H + 2 * O + E,
    "[M+Cl]-": 34.96885268 + E,
}
MASS = dict(C=12.0, H=H, N=N, O=O, P=30.97376163, S=31.97207100, F=18.99840322,
            Cl=34.96885268, Br=78.9183371, I=126.904473, Na=22.9897692809, K=38.96370668,
            Si=27.9769265325, B=11.0093054, Se=79.9165213, Li=7.01600455, Mg=23.985041700,
            Ca=39.96259098, Fe=55.9349375, Cu=62.9295975, Zn=63.9291422, As=74.9215965,
            Al=26.98153863, Co=58.933195, Mn=54.9380451, Ni=57.9353429, Cr=51.9405075,
            Sn=119.9021947, Hg=201.970643, Pt=194.9647911, Au=196.9665687, Ag=106.905097,
            Ti=47.9479463, V=50.9439595, Ge=73.9211778, Te=129.9062244, Sb=120.9038157,
            Ba=137.9052472, Sr=87.9056121, Rb=84.911789738, Cs=132.905451933, Be=9.0121822,
            Ga=68.9255736, W=183.9509312, Mo=97.9054082, Pb=207.9766521, Tl=204.9744275,
            Cd=113.9033585, Zr=89.9047044, Nb=92.9063781, Ru=102.905504, Rh=102.905506,
            Pd=105.903486, Re=186.9557531, Ir=192.9629264, Os=191.9614807,
            He=4.00260325415, D=2.0141017778)
FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


@lru_cache(maxsize=200000)
def formula_mass(formula: str) -> float:
    if not isinstance(formula, str) or not formula:
        return math.nan
    f = formula.replace("+", "").replace("-", "")
    pos = 0
    total = 0.0
    for m in FORMULA_RE.finditer(f):
        if m.start() != pos or m.group(1) not in MASS:
            return math.nan
        pos = m.end()
        total += MASS[m.group(1)] * int(m.group(2) or 1)
    return total if pos == len(f) and total > 0 else math.nan


def key_split(key: str) -> str:
    # Fixed, molecule-disjoint split; approximately 20% evaluation.
    return "eval" if int(hashlib.sha1(key.encode("ascii")).hexdigest()[:8], 16) % 5 == 0 else "fit"


def corrected(raw_ppm, centre_ppm):
    """Exact candidate ppm after target *= (1 + centre_ppm*1e-6)."""
    raw = np.asarray(raw_ppm, dtype=np.float64)
    return ((1.0 + raw * 1e-6) / (1.0 + float(centre_ppm) * 1e-6) - 1.0) * 1e6


def summarize(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    a = np.abs(x)
    qs = [0, 1, 5, 25, 50, 75, 90, 95, 99, 99.5, 100]
    out = dict(n=int(len(x)), mean=float(x.mean()), std=float(x.std()),
               median=float(np.median(x)), mad_sigma=float(1.4826 * np.median(np.abs(x - np.median(x)))),
               signed_quantiles={str(q): float(v) for q, v in zip(qs, np.percentile(x, qs))},
               abs_quantiles={str(q): float(v) for q, v in zip(qs, np.percentile(a, qs))})
    for t in (1, 2, 3, 5, 6.6, 8.5, 10, 20):
        out[f"within_{t}"] = float((a <= t).mean())
    return out


def auc_smaller_error(truth, decoy):
    """P(|decoy error| > |truth error|), with ties half credit (Mann-Whitney AUC)."""
    from scipy.stats import rankdata
    t = np.abs(np.asarray(truth, dtype=np.float64))
    d = np.abs(np.asarray(decoy, dtype=np.float64))
    good = np.isfinite(t) & True
    t = t[good]
    d = d[np.isfinite(d)]
    if not len(t) or not len(d):
        return None
    ranks = rankdata(np.concatenate([t, d]), method="average")
    return float(1.0 - (ranks[:len(t)].sum() - len(t) * (len(t) + 1) / 2) / (len(t) * len(d)))


def main():
    t0 = time.time()
    cols = ["ingest_lib", "inchikey14", "molecular_formula", "adduct", "precursor_mz", "instrument_type"]
    table = pq.read_table(ROOT / "data/train.parquet", columns=cols, filters=[
        ("ingest_lib", "in", ["enveda-180", "enveda-np-examples"]),
        ("instrument_type", "=", "timsTOF"), ("adduct", "in", TEST_ADDUCTS)])
    df = table.to_pandas()
    print(f"Enveda/timsTOF test-adduct rows: {len(df):,}; load {time.time()-t0:.1f}s", flush=True)
    print("libraries:", df.ingest_lib.value_counts().to_dict(), flush=True)
    print("adducts:", df.adduct.value_counts().to_dict(), flush=True)
    df["precursor_mz"] = pd.to_numeric(df.precursor_mz, errors="coerce")
    df["nm"] = df.precursor_mz - df.adduct.map(SHIFT)
    df = df[df.inchikey14.notna() & np.isfinite(df.nm) & (df.nm > 50) & df.molecular_formula.notna()].copy()
    df["inchikey14"] = df.inchikey14.astype(str)
    df["split"] = df.inchikey14.map(key_split)
    print(f"valid rows: {len(df):,}; molecules: {df.inchikey14.nunique():,}", flush=True)

    records = []
    spectrum_rows = []
    dropped = Counter()
    for j, (key, g) in enumerate(df.groupby("inchikey14", sort=True)):
        tm = formula_mass(str(g.molecular_formula.iloc[0]))
        if not np.isfinite(tm):
            dropped["formula_mass"] += 1
            continue
        nm = g.nm.to_numpy(dtype=np.float64)
        raw_spec = (tm - nm) / nm * 1e6
        target = float(np.median(nm))
        raw_mol = float((tm - target) / target * 1e6)
        split = str(g.split.iloc[0])
        records.append(dict(key=key, split=split, target=target, true_mass=tm, raw_ppm=raw_mol,
                            n_spectra=len(g), library=str(g.ingest_lib.iloc[0]),
                            adducts=";".join(sorted(set(g.adduct.astype(str))))))
        spectrum_rows.append((split, raw_spec))
        if (j + 1) % 25000 == 0:
            print(f"  grouped {j+1:,}; elapsed {time.time()-t0:.1f}s", flush=True)
    M = pd.DataFrame(records)
    print(f"molecules with valid formula mass: {len(M):,}; dropped {dict(dropped)}", flush=True)

    fit_mol = M.loc[M.split == "fit", "raw_ppm"].to_numpy()
    centre = float(np.median(fit_mol))
    fit_spec = np.concatenate([x for s, x in spectrum_rows if s == "fit"])
    eval_spec = np.concatenate([x for s, x in spectrum_rows if s == "eval"])
    centre_spec = float(np.median(fit_spec))
    M["corrected_ppm"] = corrected(M.raw_ppm.to_numpy(), centre)
    fit_corr = M.loc[M.split == "fit", "corrected_ppm"].to_numpy()
    sigma = float(1.4826 * np.median(np.abs(fit_corr - np.median(fit_corr))))
    central = fit_corr[np.abs(fit_corr) <= 10]
    sigma_rms10 = float(np.sqrt(np.mean(central ** 2)))
    sigma_full = float(np.std(fit_corr))
    M.to_parquet(OUT / "train_molecules.parquet", index=False)

    # Pool decoys on a fixed 20k subset of the untouched evaluation molecules.
    P = pd.read_parquet(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",
                        columns=["key", "mass"])
    pmass = P.mass.to_numpy(dtype=np.float64)
    pkey = P.key.astype(str).to_numpy()
    del P
    assert np.all(np.diff(pmass) >= 0), "pool is not mass sorted"
    ev = M[M.split == "eval"].sort_values("key").head(20000)
    dec_raw, dec_corr, truth_raw, truth_corr = [], [], [], []
    counts = {w: dict(raw=[], corrected=[]) for w in (5, 6.6, 8.5, 10)}
    cover = {w: dict(raw=[], corrected=[]) for w in (5, 6.6, 8.5, 10)}
    for j, r in enumerate(ev.itertuples(index=False)):
        target = float(r.target)
        # The union only needs +/-10 ppm around raw and corrected targets; 15 ppm is a safe superset.
        lo = int(np.searchsorted(pmass, target * (1 - 15e-6), "left"))
        hi = int(np.searchsorted(pmass, target * (1 + 15e-6), "right"))
        ids = np.arange(lo, hi)
        ids = ids[pkey[ids] != r.key]
        praw = (pmass[ids] - target) / target * 1e6
        pcorr = corrected(praw, centre)
        keep = np.abs(praw) <= 10.0       # same candidate list: isolates the scoring change
        if keep.any():
            dec_raw.append(praw[keep])
            dec_corr.append(pcorr[keep])
            truth_raw.append(float(r.raw_ppm))
            truth_corr.append(float(r.corrected_ppm))
        traw = abs(float(r.raw_ppm))
        tcorr = abs(float(r.corrected_ppm))
        for w in counts:
            counts[w]["raw"].append(int((np.abs(praw) <= w).sum()))
            counts[w]["corrected"].append(int((np.abs(pcorr) <= w).sum()))
            cover[w]["raw"].append(bool(traw <= w))
            cover[w]["corrected"].append(bool(tcorr <= w))
        if (j + 1) % 5000 == 0:
            print(f"  decoy windows {j+1:,}/{len(ev):,}; elapsed {time.time()-t0:.1f}s", flush=True)
    dr = np.concatenate(dec_raw)
    dc = np.concatenate(dec_corr)
    tr = np.asarray(truth_raw)
    tc = np.asarray(truth_corr)
    count_summary = {}
    for w in counts:
        a = np.asarray(counts[w]["raw"], dtype=float)
        b = np.asarray(counts[w]["corrected"], dtype=float)
        cover_a = np.asarray(cover[w]["raw"], dtype=float)
        cover_b = np.asarray(cover[w]["corrected"], dtype=float)
        count_summary[str(w)] = dict(
            raw_decoy_median=float(np.median(a)), corrected_decoy_median=float(np.median(b)),
            raw_decoy_mean=float(a.mean()), corrected_decoy_mean=float(b.mean()),
            mean_decoy_change=float((b-a).mean()), median_decoy_change=float(np.median(b-a)),
            fewer_decoys_frac=float((b<a).mean()), more_decoys_frac=float((b>a).mean()),
            raw_truth_coverage=float(cover_a.mean()), corrected_truth_coverage=float(cover_b.mean()),
            coverage_delta=float((cover_b-cover_a).mean()))

    evm = M[M.split == "eval"]
    fitm = M[M.split == "fit"]
    summary = dict(
        protocol=dict(rows="Enveda ingest_lib in {enveda-180,enveda-np-examples}; instrument_type=timsTOF; ten test adducts",
                      split="sha1(inchikey14) mod 5 == 0 is evaluation; all other molecules fit global centre/width",
                      sign="ppm=(candidate neutral mass - precursor-derived neutral mass)/precursor-derived neutral mass*1e6",
                      correction="target *= 1 + centre*1e-6; centre is median raw truth ppm on fit molecules",
                      decoys="v2 pool (train structures + COCONUT); up to 20,000 sorted evaluation keys; same raw 10-ppm list for error/AUC",
                      nist=False, trained_model=False),
        input=dict(rows_after_validity_filter=int(len(df)), molecules=int(len(M)),
                   fit_molecules=int(len(fitm)), eval_molecules=int(len(evm)),
                   fit_spectra=int(len(fit_spec)), eval_spectra=int(len(eval_spec)),
                   decoy_eval_molecules=int(len(ev)), decoy_molecules_with_raw10_candidates=int(len(tr)),
                   decoy_rows=int(len(dr))),
        calibration=dict(global_centre_ppm=centre, spectrum_weighted_centre_ppm=centre_spec,
                         gaussian_sigma_robust_ppm=sigma, gaussian_sigma_central_rms10_ppm=sigma_rms10,
                         gaussian_sigma_full_std_ppm=sigma_full,
                         gaussian_weight_matching_shipped_penalty_at_8ppm=float(0.15 / (0.5 * (8.0 / sigma) ** 2))),
        distributions=dict(
            fit_truth_raw=summarize(fit_mol), fit_truth_corrected=summarize(fit_corr),
            eval_truth_raw=summarize(evm.raw_ppm.to_numpy()),
            eval_truth_corrected=summarize(evm.corrected_ppm.to_numpy()),
            eval_spectrum_truth_raw=summarize(eval_spec),
            eval_spectrum_truth_corrected=summarize(corrected(eval_spec, centre_spec)),
            eval_decoy_raw=summarize(dr), eval_decoy_corrected=summarize(dc)),
        discrimination=dict(auc_definition="P(|decoy error| > |truth error|), ties half credit",
                            auc_raw=auc_smaller_error(tr, dr), auc_corrected=auc_smaller_error(tc, dc),
                            truth_rows_for_auc=int(len(tr)), decoy_rows_for_auc=int(len(dr))),
        windows=count_summary,
    )
    (OUT / "train_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(dict(calibration=summary["calibration"], discrimination=summary["discrimination"],
                          windows=summary["windows"]), indent=1), flush=True)
    print("eval truth raw:", summary["distributions"]["eval_truth_raw"], flush=True)
    print("eval truth corrected:", summary["distributions"]["eval_truth_corrected"], flush=True)
    print("eval decoy raw:", summary["distributions"]["eval_decoy_raw"], flush=True)
    print("eval decoy corrected:", summary["distributions"]["eval_decoy_corrected"], flush=True)
    print(f"wrote {OUT/'train_summary.json'}; total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
