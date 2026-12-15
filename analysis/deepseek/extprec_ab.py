"""Same experiment as extprec.py, but for the libraries the shipped notebook actually loads:
Source A (`ext/extlibA`, the GNPS rebuild `casmi26-extlib-gnps-full`) and Source B (MassBank harmonized,
`ext/massbank/spectra.parquet`). Stage 7's Source C (extlib2) is off in the scored config and is covered by
`extprec.md`.

Loading code copied from `kaggle/a511-nist/casmi26-a511-nist.ipynb`, cell 27 (`_apex_extlib_overlay`), extracted at
`analysis/deepseek/_stage7_cell_27.py`:

  L250-297  Source A:  read ext_meta.parquet; drop rows whose `source_library` contains 'NIST' (rule 750330, twice
            in the cell); drop rows with exact_mass <= 0 / NaN when the column exists; per row
            mode = 1 if 'pos' in ionization_mode, prec = precursor_mz, adduct, nm = exact_mass (fallback prec-delta),
            peaks = mz_all[idx], in_all[idx] with (mz>0)&(it>0), drop <3 peaks, sort by mz
  L299-331  Source B:  glob '**/spectra.parquet' preferring paths containing 'massbank'; read
            ['smiles','exact_mass','ion_mode','mzs','intensities','is_casmi_subset'];
            keep (~is_casmi_subset) & smiles.notna(); mode from ion_mode; adduct '[M+H]+'/[M-H]-';
            prec = exact_mass + 1.007276*mode; peaks filtered (mz>0)&(it>0), <3 dropped, sorted by mz
  L385-388  both sources concatenated (A first) and stable-sorted on precursor_mz (index 1) because
            EXTLIB_CROSS_ADDUCT is False
  L390-467  cosine / K_PEAKS / mass gate: reused verbatim from extprec.py (same source file, same functions)

Queries, truth keys, sampling (3,000 enveda-180 molecules, default_rng(0)) and the sanpier validation subset are
imported from extprec.py unchanged.

Run:  py -3.14 -X utf8 analysis/deepseek/extprec_ab.py [--n 3000] [--tag ext]
Out:  analysis/deepseek/extprec_ab_rows_{A,B,A+B}_{base,floor}.csv, extprec_ab_summary*.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extprec as E      # noqa: E402  (calc_cosine, ref_peaks, keys, load_queries, ADDUCT_DELTA, K_PEAKS, ...)

ROOT = r"C:/Users/adity/Downloads/Enveda"
OUT = os.path.join(ROOT, "analysis", "deepseek")


def _flat(pairs, src_name):
    """[(mz array, it array), ...] -> flat arrays + offsets (the ext2 layout, so ref_peaks() works unchanged)."""
    off = np.zeros(len(pairs) + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(p[0]) for p in pairs])
    mz = np.concatenate([p[0] for p in pairs]) if pairs else np.zeros(0)
    it = np.concatenate([p[1] for p in pairs]) if pairs else np.zeros(0)
    print(f"[{src_name}] {len(pairs)} reference spectra, {len(mz)} peaks", flush=True)
    return off, mz, it


def load_A():
    """Cell 27 L250-297, verbatim logic (mmap slices, mask, <3 drop, mz sort)."""
    meta_path = sorted(glob.glob(os.path.join(ROOT, "ext", "**", "ext_meta.parquet"), recursive=True), key=len)[0]
    mz_path = sorted(glob.glob(os.path.join(ROOT, "ext", "**", "ext_mz.npy"), recursive=True), key=len)[0]
    in_path = sorted(glob.glob(os.path.join(ROOT, "ext", "**", "ext_in.npy"), recursive=True), key=len)[0]
    meta_df = pd.read_parquet(meta_path)
    n0 = len(meta_df)
    nist = meta_df["source_library"].astype(str).str.contains("NIST", case=False, na=False)
    meta_df = meta_df[~nist].copy()
    mass_path = os.path.join(os.path.dirname(meta_path), "ext_mass.parquet")
    mass_df = pd.read_parquet(mass_path) if os.path.isfile(mass_path) else None
    if mass_df is not None and "exact_mass" in mass_df.columns and len(mass_df) == len(meta_df):
        meta_df["exact_mass"] = mass_df["exact_mass"].values
    if "exact_mass" in meta_df.columns:
        meta_df = meta_df[meta_df["exact_mass"].notna() & (meta_df["exact_mass"] > 0)].copy()
    print(f"[A] rows {n0} -> {len(meta_df)} (NIST dropped {int(nist.sum())}, "
          f"ext_mass.parquet {'yes' if mass_df is not None else 'no'})", flush=True)
    mz_all = np.load(mz_path, mmap_mode="r")
    in_all = np.load(in_path, mmap_mode="r")
    precs, modes, smis, keys, pairs = [], [], [], [], []
    for idx, row in meta_df.iterrows():
        try:
            mode = 1 if 'pos' in str(row.get('ionization_mode', 'pos')).lower() else -1
            prec = float(row['precursor_mz'])
            adduct = str(row.get('adduct', ''))
            delta = E.ADDUCT_DELTA.get(adduct, 1.007276 * mode)
            nm = float(row.get('exact_mass', prec - delta))
            if not np.isfinite(nm) or nm <= 0:
                nm = prec - delta
            smi = str(row['normalized_smiles'])
            key = str(row.get('inchikey14', ''))
            mz_p = np.asarray(mz_all[idx], dtype=np.float64)
            it_p = np.asarray(in_all[idx], dtype=np.float64)
            mask = (mz_p > 0) & (it_p > 0)
            mz_p, it_p = mz_p[mask], it_p[mask]
            if len(mz_p) < 3:
                continue
            o = np.argsort(mz_p)
            pairs.append((mz_p[o], it_p[o]))
            precs.append(prec); modes.append(mode); smis.append(smi); keys.append(key)
        except Exception:
            continue
    off, mz, it = _flat(pairs, "A")
    return dict(prec=np.array(precs, float), mode=np.array(modes, np.int8), smi=np.array(smis, object),
                key=np.array(keys, object), st=off[:-1], en=off[1:], mz=mz, it=it)


def load_B():
    """Cell 27 L299-331, verbatim logic."""
    hits = sorted([p for p in glob.glob(os.path.join(ROOT, "ext", "**", "spectra.parquet"), recursive=True)],
                  key=lambda p: ('massbank' not in p.lower(), len(p)))
    df = pd.read_parquet(hits[0], columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities',
                                           'is_casmi_subset', 'inchikey'])
    df = df[(~df.is_casmi_subset.astype(bool)) & df.smiles.notna()]
    print(f"[B] {hits[0]} rows kept {len(df)}", flush=True)
    precs, modes, smis, keys, pairs = [], [], [], [], []
    for row in df.itertuples(index=False):
        try:
            mode = 1 if 'pos' in str(row.ion_mode).lower() else -1
            nm = float(row.exact_mass)
            prec = nm + (1.007276 * mode)
            smi = str(row.smiles)
            key = str(row.inchikey)[:14] if row.inchikey is not None else ''   # coverage diagnostic only; the cell
            #                                                                  passes key='' for Source B
            mz_p = np.asarray(row.mzs, dtype=np.float64)
            it_p = np.asarray(row.intensities, dtype=np.float64)
            mask = (mz_p > 0) & (it_p > 0)
            mz_p, it_p = mz_p[mask], it_p[mask]
            if len(mz_p) < 3:
                continue
            o = np.argsort(mz_p)
            pairs.append((mz_p[o], it_p[o]))
            precs.append(prec); modes.append(mode); smis.append(smi); keys.append(key)
        except Exception:
            continue
    off, mz, it = _flat(pairs, "B")
    return dict(prec=np.array(precs, float), mode=np.array(modes, np.int8), smi=np.array(smis, object),
                key=np.array(keys, object), st=off[:-1], en=off[1:], mz=mz, it=it)


def merge(sets, names):
    """Concatenate (A first, then B) and stable-sort on precursor_mz - L385-388.

    Only the per-reference fields are permuted; the flat peak arrays keep their build order, which is why each
    reference carries its own (st, en) slice into them."""
    cat = {k: np.concatenate([s[k] for s in sets]) for k in ("prec", "mode", "smi", "key")}
    mz, it, st, en, src = [], [], [], [], []
    base = 0
    for s, name in zip(sets, names):
        mz.append(s["mz"]); it.append(s["it"])
        st.append(s["st"] + base); en.append(s["en"] + base)
        src.append(np.array([name] * len(s["prec"]), object))
        base += len(s["mz"])
    cat.update(st=np.concatenate(st), en=np.concatenate(en), src=np.concatenate(src),
               mz=np.concatenate(mz), it=np.concatenate(it))
    order = np.argsort(cat["prec"], kind='stable')
    for k in ("prec", "mode", "smi", "key", "st", "en", "src"):
        cat[k] = cat[k][order]
    assert cat["en"].max() == len(cat["mz"]), (cat["en"].max(), len(cat["mz"]))
    return cat


def run(mols, refs, sqrt_int=True, floor_frac=0.0, cap_spectra=48):
    """extprec.run() plus the source of the winning reference spectrum."""
    out = []
    t0 = time.time()
    for j, mol in enumerate(mols):
        best = (0.0, 0, None, None, 0.0, None, '')      # cos, n_matched, k, smi, q_nm, adduct, src
        for q in mol["spectra"][:cap_spectra]:
            qm, qi, q_prec, q_mode = q["mz"], q["it"], q["prec"], q["mode"]
            tol = q_prec * 10e-6 + 0.002                                   # L451
            lo = np.searchsorted(refs["prec"], q_prec - tol, 'left')
            hi = np.searchsorted(refs["prec"], q_prec + tol, 'right')
            if hi <= lo:
                continue
            cand = np.arange(lo, hi)
            cand = cand[refs["mode"][cand] == q_mode]                      # L456
            if not len(cand):
                continue
            if floor_frac > 0.0:
                keep = qi >= floor_frac * qi.max()
                qmu, qiu = qm[keep], qi[keep]
            else:
                qmu, qiu = qm, qi
            for k in cand:
                pk = E.ref_peaks(refs, k, floor_frac)
                if pk is None:
                    continue
                cos, nm = E.calc_cosine(qmu, qiu, pk[0], pk[1], sqrt_int=sqrt_int)
                if nm >= E.K_PEAKS and cos > best[0]:
                    best = (cos, nm, int(k), refs["smi"][k], q["nm"], q["adduct"], refs["src"][k])
        cos, nm, k, hsmi, qnm, adduct, src = best
        mass_pass, ppm, hit_scorer, hit_s7, mw = None, None, '', '', None
        if hsmi is not None:
            hit_scorer = E.mk_scorer(hsmi)
            hit_s7 = E.mk_s7(hsmi)
            mw = E.mk_mw(hsmi)
            if mw is not None and qnm is not None and qnm > 0:
                ppm = (mw - qnm) / qnm * 1e6
                mass_pass = abs(ppm) <= E.MAX_PPM
        out.append(dict(ik=mol["ik"], truth=mol["truth"], truth_s7=mol["truth_s7"],
                        n_spectra=len(mol["spectra"]),
                        fallback_adduct=any(s["fallback"] for s in mol["spectra"]),
                        best_cos=cos, n_matched=nm, src=src, hit_smi=hsmi if hsmi else '',
                        hit_key=hit_scorer, hit_key_s7=hit_s7, hit_mw=mw, q_nm=qnm, q_adduct=adduct,
                        mass_ppm=ppm, mass_pass=mass_pass,
                        correct=bool(mass_pass and hit_scorer and hit_scorer == mol["truth"])))
        if (j + 1) % 1000 == 0:
            print(f"  {j+1}/{len(mols)} mols, {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(out)


def bands(df, label=""):
    hp = df[df.mass_pass.fillna(False).astype(bool)]
    out = dict(label=label, n_mol=len(df), n_hit=len(hp), n_correct=int(hp.correct.sum()),
               truth_in_lib=float(df.truth_in_lib.mean()) if "truth_in_lib" in df else None,
               n_val=int(df.val_split.sum()),
               val_truth_in_lib=float(df[df.val_split].truth_in_lib.mean()) if df.val_split.any() else 0.0,
               val_n_hit=int(hp.val_split.sum()), val_n_correct=int(hp[hp.val_split].correct.sum()),
               bands={}, src_mix={})
    for lo, hi, lab in E.BANDS:
        b = hp[(hp.best_cos >= lo) & (hp.best_cos < hi)]
        bv = b[b.val_split]
        out["bands"][lab] = dict(n=len(b), correct=int(b.correct.sum()),
                                 prec=round(float(b.correct.mean()), 4) if len(b) else None,
                                 mol_share=round(len(b) / len(df), 4),
                                 truth_in_lib=round(float(b.truth_in_lib.mean()), 3) if len(b) else None,
                                 val_n=len(bv), val_correct=int(bv.correct.sum()))
    if "src" in hp:
        out["src_mix"] = {s: int(n) for s, n in hp.src.value_counts().items()}
    out["mass_rejected"] = int(len(df[(df.hit_smi != '') & (df.mass_pass.fillna(False) == False)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = (a.tag + "_") if a.tag else ""
    t0 = time.time()

    E.mk_scorer, E.mk_s7, E.mk_mw = E.make_keys()

    pop = pq.read_table(E.TRAIN, columns=["inchikey14"],
                        filters=[("ingest_lib", "=", "enveda-180")]).to_pandas()
    keys = np.array(sorted(pop.inchikey14.dropna().unique()), dtype=object)
    np.random.default_rng(a.seed).shuffle(keys)
    sel = keys[:a.n]
    mo = pd.read_parquet(E.SPLIT, columns=["key", "split"])
    hold = set(mo.key[mo.split == "validation"].astype(str))
    mols = E.load_queries(sel, E.mk_scorer, E.mk_s7, E.mk_mw)
    print(f"[queries] {len(mols)} molecules, {sum(len(m['spectra']) for m in mols)} spectra, "
          f"{time.time()-t0:.0f}s", flush=True)

    A, B = load_A(), load_B()
    sets = {"A": (merge([A], ["A"]), set(A["key"]) - {""}),
            "B": (merge([B], ["B"]), set()),
            "A+B": (merge([A, B], ["A", "B"]), set(A["key"]) - {""})}
    query_raw = set(m["ik"] for m in mols)
    summary = {}
    for name, (refs, _) in sets.items():
        # truth-in-library coverage: stored library key (A: inchikey14 column of ext_meta; B: MassBank `inchikey`)
        # restricted to the query molecules' raw keys, then canonicalised with the scorer key (as in extprec.py)
        raw_hit = {s for s, k in zip(refs["smi"], refs["key"]) if k in query_raw}
        refs["lib_keyset"] = {E.mk_scorer(s) for s in raw_hit}
        refs["lib_keyset"].discard("")
        print(f"[{name}] references {len(refs['prec'])}, library structures with a query raw key "
              f"{len(raw_hit)} -> {len(refs['lib_keyset'])} scorer keys, {time.time()-t0:.0f}s", flush=True)
        for variant, kw in [("base", dict(sqrt_int=True, floor_frac=0.0)),
                            ("floor", dict(sqrt_int=True, floor_frac=0.01))]:
            df = run(mols, refs, **kw)
            df["val_split"] = df.ik.isin(hold)
            df["truth_in_lib"] = df.truth.isin(refs["lib_keyset"]) & (df.truth != "")
            df.to_csv(os.path.join(OUT, f"extprec_ab_rows_{tag}{name.replace('+', 'p')}_{variant}.csv"), index=False)
            summary[f"{name}_{variant}"] = bands(df, f"{name} {variant}")
            print(f"[{name}/{variant}] hits {summary[f'{name}_{variant}']['n_hit']} "
                  f"correct {summary[f'{name}_{variant}']['n_correct']} ({time.time()-t0:.0f}s)", flush=True)

    json.dump(summary, open(os.path.join(OUT, f"extprec_ab_summary{'_' + a.tag if a.tag else ''}.json"), "w"),
              indent=1)
    for k, v in summary.items():
        print(f"\n== {k}: mol {v['n_mol']} hits {v['n_hit']} corr {v['n_correct']} "
              f"cov {v['truth_in_lib']:.4f} val_hits {v['val_n_hit']} val_corr {v['val_n_correct']} "
              f"src {v['src_mix']}")
        for b, r in v["bands"].items():
            print(f"   {b:<12} n={r['n']:>4} corr={r['correct']:>4} prec={r['prec']} "
                  f"mols={100*(r['mol_share'] or 0):.2f}% cov={r['truth_in_lib']} val={r['val_n']}/{r['val_correct']}")


if __name__ == "__main__":
    main()
