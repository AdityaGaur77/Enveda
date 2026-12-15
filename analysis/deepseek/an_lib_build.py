"""Build the analogue libraries: train (shipped), train without enveda-180 (cold), and the two
external files (taeyangg4/casmi26-extlib-gnps-full, samartalwar massbank-harmonized, NIST rows dropped).

Every part is written in the notebook's own library format:
    library[adduct] = dict(ptr, bins (0.01 Da int), amp, prec, ik)
so `library_raw_edges` from the notebook can run on any concatenation unchanged. Peaks go through
`_nnet_lib_finish`, the notebook's own group reducer, so ext and train entries are built by the same code.

Outputs (analysis/deepseek/work/anlib/):
    train_full.npz  train_cold.npz  ext.npz     library arrays
    <stem>_struct.parquet                        (ik, smiles)
    train_cold.parquet                           the filtered train table the cold loader reads

Run: python analysis/deepseek/an_lib_build.py [--skip-train] [--skip-ext]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = ROOT / "analysis/deepseek/work/anlib"
WORK.mkdir(parents=True, exist_ok=True)
ADDUCTS = ("[M+H]+", "[M-H]-")


def notebook_nnet():
    nb = json.loads((ROOT / "kaggle/p514-kz/casmi26-p514-kz.ipynb").read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def build_spectra" in "".join(c["source"]))
    head = cell.split("\ndef run(")[0]
    ns = {"__name__": "nnet_cell"}
    exec(compile(head, "<nnet-cell>", "exec"), ns)
    return ns


def dump_library(library, structures, stem):
    arrays = {}
    for ad in ADDUCTS:
        lib = library[ad]
        arrays[ad + "|ptr"] = np.asarray(lib["ptr"], np.int64)
        arrays[ad + "|bins"] = np.asarray(lib["bins"], np.int64)
        arrays[ad + "|amp"] = np.asarray(lib["amp"], np.float64)
        arrays[ad + "|prec"] = np.asarray(lib["prec"], np.float64)
        arrays[ad + "|ik"] = np.asarray([str(x) for x in lib["ik"]], dtype="U14")
    np.savez(WORK / f"{stem}.npz", **arrays)
    pd.DataFrame({"ik": list(structures.keys()), "smiles": list(structures.values())}).to_parquet(
        WORK / f"{stem}_struct.parquet", index=False)
    return {ad: int(len(library[ad]["prec"])) for ad in ADDUCTS}, len(structures)


def load_part(stem):
    z = np.load(WORK / f"{stem}.npz")
    library = {ad: dict(ptr=z[ad + "|ptr"], bins=z[ad + "|bins"], amp=z[ad + "|amp"],
                        prec=z[ad + "|prec"], ik=z[ad + "|ik"]) for ad in ADDUCTS}
    st = pd.read_parquet(WORK / f"{stem}_struct.parquet")
    return library, dict(zip(st.ik.astype(str), st.smiles.astype(str)))


def assemble(ns, peaks_m, peaks_w, row_of_peak, codes, cand, prec, ik_row, smi_row, ad_row, valid=None):
    """Group-consensus via the notebook's `_nnet_lib_finish`; returns (library, structures)."""
    ng = int(codes.max()) + 1
    keep_row = cand & np.isfinite(prec)
    gprec = pd.Series(prec[keep_row]).groupby(codes[keep_row]).median().reindex(range(ng)).to_numpy()
    sel = keep_row[row_of_peak]
    if valid is not None:
        sel &= valid
    ug, ub, amp = ns["_nnet_lib_finish"](peaks_m[sel], peaks_w[sel], codes[row_of_peak][sel], gprec, ng)
    present = np.unique(ug)
    first = pd.Series(np.arange(len(codes))[keep_row]).groupby(codes[keep_row]).min()
    frow = np.full(ng, -1, np.int64)
    frow[first.index.to_numpy()] = first.to_numpy()
    iks = ik_row[frow[present]]
    smiles = smi_row[frow[present]]
    ads = ad_row[frow[present]]
    cnt = np.bincount(ug, minlength=ng)
    lib = {}
    for a in ADDUCTS:
        mask = ads == a
        groups = present[mask]
        take = np.isin(ug, groups)
        lib[a] = dict(ptr=np.concatenate([[0], np.cumsum(cnt[groups])]), bins=ub[take], amp=amp[take],
                      prec=gprec[groups], ik=iks[mask])
    structures = {str(k): str(s) for k, s in zip(iks, smiles) if isinstance(s, str) and s and s != "nan"}
    return lib, structures


def build_extlibA(ns):
    meta = pd.read_parquet(ROOT / "ext/extlibA/ext_meta.parquet")
    keep = (meta.adduct.isin(ADDUCTS) & ~meta.source_library.astype(str).str.contains("NIST", case=False)).to_numpy()
    meta = meta[keep].reset_index(drop=True)
    mz = np.load(ROOT / "ext/extlibA/ext_mz.npy", mmap_mode="r")
    it = np.load(ROOT / "ext/extlibA/ext_in.npy", mmap_mode="r")
    rows = np.flatnonzero(keep)
    mm = np.asarray(mz[rows], np.float64)
    ww = np.asarray(it[rows], np.float64)
    valid = (mm > 0) & (ww > 0)                      # zero padding, and dropped peaks
    prec = meta.precursor_mz.to_numpy(np.float64)
    key = meta.inchikey14.astype(str) + "|" + meta.adduct.astype(str)
    codes, _ = pd.factorize(key, sort=False)
    rank = pd.Series(codes).groupby(codes).cumcount().to_numpy()
    cand = rank < ns["_NNET_LIB_ROWS"]
    row_of_peak = np.repeat(np.arange(len(codes)), mm.shape[1])
    # ext_in is *already* sqrt(intensity/max) and `_nnet_lib_finish` takes sqrt of what it is given,
    # so hand it the linear normalised intensity (square) or the amplitude would be int**0.25.
    lib, st = assemble(ns, mm.ravel(), ww.ravel() ** 2, row_of_peak, codes, cand, prec,
                       meta.inchikey14.astype(str).to_numpy(), meta.normalized_smiles.astype(str).to_numpy(),
                       meta.adduct.astype(str).to_numpy(), valid=valid.ravel())
    print(f"  extlibA rows {len(meta)} groups {int(codes.max()) + 1}", flush=True)
    return lib, st


def build_massbank(ns):
    mb = pd.read_parquet(ROOT / "ext/massbank/spectra.parquet",
                         columns=["inchikey", "smiles", "adduct", "precursor_mz", "mzs", "intensities"])
    mb = mb[mb.adduct.isin(ADDUCTS) & mb.inchikey.notna()].reset_index(drop=True)
    mb["ik14"] = mb.inchikey.astype(str).str[:14]
    n = mb.mzs.str.len().to_numpy()
    m = np.concatenate([np.asarray(x, np.float64) for x in mb.mzs])
    w = np.concatenate([np.asarray(x, np.float64) for x in mb.intensities])
    row_of_peak = np.repeat(np.arange(len(mb)), n)
    rowmax = np.zeros(len(mb))
    np.maximum.at(rowmax, row_of_peak, w)
    w = w / np.maximum(rowmax[row_of_peak], 1e-9)
    prec = mb.precursor_mz.to_numpy(np.float64)
    codes, _ = pd.factorize(mb.ik14 + "|" + mb.adduct.astype(str), sort=False)
    rank = pd.Series(codes).groupby(codes).cumcount().to_numpy()
    lib, st = assemble(ns, m, w, row_of_peak, codes, rank < ns["_NNET_LIB_ROWS"], prec,
                       mb.ik14.to_numpy(), mb.smiles.astype(str).to_numpy(), mb.adduct.astype(str).to_numpy())
    print(f"  massbank rows {len(mb)} groups {int(codes.max()) + 1}", flush=True)
    return lib, st


def merge(parts):
    lib_out, st_out = {}, {}
    for lib, st in parts:
        st_out.update({k: v for k, v in st.items() if k not in st_out})
        for ad in ADDUCTS:
            lib_out.setdefault(ad, []).append(lib[ad])
    out = {}
    for ad in ADDUCTS:
        ptr = [np.zeros(1, np.int64)]
        bins, amp, prec, ik = [], [], [], []
        for L in lib_out[ad]:
            ptr.append(ptr[-1][-1] + np.cumsum(np.diff(L["ptr"])))
            bins.append(np.asarray(L["bins"]))
            amp.append(np.asarray(L["amp"]))
            prec.append(np.asarray(L["prec"]))
            ik.append(np.asarray(L["ik"], dtype="U14"))
        out[ad] = dict(ptr=np.concatenate(ptr), bins=np.concatenate(bins), amp=np.concatenate(amp),
                       prec=np.concatenate(prec), ik=np.concatenate(ik))
    return out, st_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-ext", action="store_true")
    a = ap.parse_args()
    ns = notebook_nnet()
    ns["_NNET_MIN_FREE_GB"] = 0.05
    ns["_NNET_LIB_BATCH"] = 65536
    t0 = time.time()

    if not a.skip_train:
        print("train full ...", flush=True)
        lib, st = ns["load_library"](ROOT / "data/train.parquet")
        print(" ", dump_library(lib, st, "train_full"), f"{time.time() - t0:.0f}s", flush=True)
        del lib, st

        cold = WORK / "train_cold.parquet"
        if not cold.exists():
            import pyarrow as pa
            import pyarrow.compute as pc
            import pyarrow.parquet as pq
            tbl = pq.read_table(ROOT / "data/train.parquet",
                                columns=["ingest_lib", "normalized_smiles", "inchikey14", "adduct", "precursor_mz",
                                         "ms2_mzs", "ms2_normalized_intensities"],
                                filters=[("ingest_lib", "!=", "enveda-180")])
            tbl = tbl.filter(pc.is_in(tbl.column("adduct"), value_set=pa.array(list(ADDUCTS))))
            pq.write_table(tbl, cold, compression="zstd")
            print(f"  wrote cold train table rows={tbl.num_rows} {time.time() - t0:.0f}s", flush=True)
            del tbl
        print("train cold ...", flush=True)
        lib, st = ns["load_library"](cold)
        print(" ", dump_library(lib, st, "train_cold"), f"{time.time() - t0:.0f}s", flush=True)

    if not a.skip_ext:
        print("extlibA ...", flush=True)
        l1, s1 = build_extlibA(ns)
        print(f"  extlibA groups {[len(l1[ad]['prec']) for ad in ADDUCTS]} {time.time() - t0:.0f}s", flush=True)
        print("massbank ...", flush=True)
        l2, s2 = build_massbank(ns)
        print(f"  massbank groups {[len(l2[ad]['prec']) for ad in ADDUCTS]} {time.time() - t0:.0f}s", flush=True)
        lib, st = merge([(l1, s1), (l2, s2)])
        print(" ", dump_library(lib, st, "ext"), f"{time.time() - t0:.0f}s", flush=True)

    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
