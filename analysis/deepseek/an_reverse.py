"""AN-REVERSE — score each deployed top-5 candidate by its own analogue neighbourhood.

For candidate C (structure from the deployed neighbour list), find library structures with
Morgan Tanimoto >= 0.6 to C, excluding the query's own key / sanpier key and C itself, then
ask whether those analogues' spectra match the QUERY (modified cosine).  A wrong isomer has
close analogues whose spectra do not match the query.

Bench: the deployed neighbour lists (ranks 1-5) on the 100-molecule big_depth bench, warm and
cold exactly as in an_cold.md.  Truth structure comes from the PubChem window the frozen bench
uses (`analog_bench._window`).

Run: py -3.14 -X utf8 analysis\\deepseek\\an_reverse.py --scenario warm --out an_reverse_warm.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from an_ret_candidates import nnet_ns  # noqa: E402

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
THR = 0.6
CAP = 20
MARGIN = 0.05
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
PPM = 10.0


def pack_smiles(smi):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return np.packbits(GEN.GetFingerprintAsNumPy(mol))


def windowed(target, mass, off, buf):
    tol = target * PPM * 1e-6
    lo = int(np.searchsorted(mass, target - tol, "left"))
    hi = int(np.searchsorted(mass, target + tol, "right"))
    if hi <= lo:
        return lo, hi, []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return lo, hi, [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=("warm", "cold"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--margin", type=float, default=MARGIN)
    args = ap.parse_args()

    nb_name = "analog_deployed_neighbors.parquet" if args.scenario == "warm" else "an_cold_enveda_neighbors.parquet"
    cand_name = "an_ret_candidates_warm.parquet" if args.scenario == "warm" else "an_ret_candidates_cold.parquet"
    train = ROOT / "data" / "train.parquet" if args.scenario == "warm" else WORK / "an_cold" / "train_no_enveda.parquet"

    t0 = time.time()
    ns = nnet_ns()
    ns["_NNET_MIN_FREE_GB"] = 0.3
    library, structures = ns["load_library"](train)
    modcos_fn = ns["modified_cosine"]
    print("library", len(structures), "structures", round(time.time() - t0, 1), "s", flush=True)

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["molecule_id"] = sp.inchikey14.astype(str)
    test = sp.drop(columns=["inchikey14"])
    spectra = ns["build_spectra"](test, set(pop.key.astype(str)))

    nb = pd.read_parquet(WORK / nb_name)
    cand = pd.read_parquet(WORK / cand_name, columns=["key", "libkey", "adduct", "strict"])
    nb = nb.merge(cand.drop_duplicates(["key", "libkey"]), on=["key", "libkey"], how="left")
    if args.limit:
        keep = set(nb.key.astype(str).unique()[:args.limit])
        nb = nb[nb.key.astype(str).isin(keep)]
    print("rows", len(nb), "queries", nb.key.nunique(), flush=True)

    # library fingerprints
    t1 = time.time()
    libkeys = list(structures)
    P = np.zeros((len(libkeys), 256), np.uint8)
    ok = np.zeros(len(libkeys), bool)
    for i, k in enumerate(libkeys):
        p = pack_smiles(structures[k])
        if p is not None:
            P[i], ok[i] = p, True
    counts = np.bitwise_count(P).sum(1, dtype=np.int32)
    pos = {k: i for i, k in enumerate(libkeys)}
    apos = {a: {str(k): i for i, k in enumerate(library[a]["ik"])} for a in library}
    print("library fingerprints", int(ok.sum()), "of", len(libkeys), round(time.time() - t1, 1), "s", flush=True)

    # query spectra + truth smiles
    mass_arr = np.load(PC / "pc_mass.npy", mmap_mode="r")
    off_arr = np.load(PC / "pc_off.npy", mmap_mode="r")
    buf_arr = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    ik_arr = np.load(POP / "pc_ik14.npy", mmap_mode="r")
    popmap = {str(r.key): r for r in pop.itertuples(index=False)}
    qmass = {str(r.key): float(r.mass) for r in pop.itertuples(index=False)}

    rows = []
    uniq = {}
    for r in nb.itertuples(index=False):
        key, prank, libkey = str(r.key), int(r.prank), str(r.libkey)
        if (key, libkey) not in uniq:
            uniq[(key, libkey)] = pack_smiles(r.smiles)
    print("candidate fps", len(uniq), round(time.time() - t1, 1), "s", flush=True)

    t2 = time.time()
    for key, group in nb.groupby("key", sort=False):
        key = str(key)
        qspecs = spectra.get(key, {})
        if not qspecs:
            continue
        mass = qmass.get(key)
        truth_smi = None
        if mass is not None:
            lo, hi, ws = windowed(mass, mass_arr, off_arr, buf_arr)
            try:
                tidx = [str(ik_arr[lo + i].decode("ascii", "ignore")) for i in range(hi - lo)].index(key)
                truth_smi = ws[tidx]
            except ValueError:
                truth_smi = None
        truth_fp = pack_smiles(truth_smi) if truth_smi else None
        san = str(group.sanpier_key.iloc[0])
        g = group.sort_values("prank")
        for rec in g.itertuples(index=False):
            prank, libkey = int(rec.prank), str(rec.libkey)
            adm = rec.adduct
            if not isinstance(adm, str) or adm not in qspecs:
                adm = sorted(qspecs)[0]
            qs = qspecs[adm]
            lj = pos.get(libkey)
            cfp = uniq.get((key, libkey))
            out = dict(key=key, prank=prank, libkey=libkey, adduct=adm,
                       modcos=float(rec.modcos), n_analog=0,
                       rev_mean=float("nan"), rev_max=float("nan"), rev_t3=float("nan"), rev_w=float("nan"),
                       tt=float("nan"))
            if truth_fp is not None and cfp is not None:
                inter = int(np.bitwise_count(cfp & truth_fp).sum())
                out["tt"] = inter / (int(np.bitwise_count(cfp).sum()) + int(np.bitwise_count(truth_fp).sum()) - inter + 1e-9)
            if cfp is not None:
                ccount = int(np.bitwise_count(cfp).sum())
                inter = np.bitwise_count(P & cfp[None, :]).sum(1, dtype=np.int32)
                sim = inter / (counts + ccount - inter + 1e-9)
                take = []
                banned = {key, san, libkey}
                for idx in np.argsort(-sim):
                    if sim[idx] < THR:
                        break
                    k2 = libkeys[idx]
                    if k2 in banned or not ok[idx]:
                        continue
                    take.append((float(sim[idx]), k2))
                    if len(take) >= CAP:
                        break
                cos = []
                for t, k2 in take:
                    j = apos.get(adm, {}).get(k2)
                    if j is None or adm not in library:
                        continue
                    lo, hi = int(library[adm]["ptr"][j]), int(library[adm]["ptr"][j + 1])
                    if hi <= lo:
                        continue
                    lmz = library[adm]["bins"][lo:hi] / 100.0
                    lamp = library[adm]["amp"][lo:hi]
                    c, _ = modcos_fn(qs, (lmz, lamp, float(library[adm]["prec"][j])))
                    cos.append((t, c))
                out["n_analog"] = len(cos)
                if cos:
                    cs = np.asarray([c for _, c in cos], np.float64)
                    ts = np.asarray([t for t, _ in cos], np.float64)
                    out["rev_mean"] = float(cs.mean())
                    out["rev_max"] = float(cs.max())
                    out["rev_t3"] = float(cs[np.argsort(-ts)[:3]].mean())
                    out["rev_w"] = float((cs * ts).sum() / max(ts.sum(), 1e-9))
            rows.append(out)
        if len(rows) % 100 < 6:
            print("progress", len(rows), round(time.time() - t2, 1), "s", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(WORK / args.out.replace(".json", ".parquet"), index=False)
    print("scored", len(df), "candidates", round(time.time() - t2, 1), "s", flush=True)

    # ---- evaluation ----
    res = summarise(df, args.margin)
    payload = dict(scenario=args.scenario, rows=json.loads(df.to_json(orient="records")),
                   margin=args.margin, thr=THR, cap=CAP, summary=res,
                   wall_secs=round(time.time() - t0, 1))
    (WORK / args.out).write_text(json.dumps(payload, indent=1, allow_nan=True), encoding="utf-8")
    print("\n".join(res["lines"]))
    print("wall", payload["wall_secs"], "s ->", WORK / args.out)


def summarise(df, margin):
    variants = ("rev_mean", "rev_max", "rev_t3", "rev_w")
    lines = []
    ones = df[df.prank == 1]
    base_tt = ones.tt.mean()
    base_hit = float((ones.tt >= 0.6).mean())
    lines.append(f"candidates {len(df)} queries {df.key.nunique()} | rank-1 TT {base_tt:.4f} hit@0.6 {base_hit:.3f}")
    out = dict(n_cand=int(len(df)), n_query=int(df.key.nunique()), base_tt=float(base_tt), base_hit=base_hit)
    for v in variants:
        swaps = fix = brk = 0
        dtt = []
        newtt = []
        for key, g in df.groupby("key"):
            g = g.sort_values("prank")
            if len(g) < 2:
                continue
            a, b = g.iloc[0], g.iloc[1]
            swap = np.isfinite(a[v]) and np.isfinite(b[v]) and (b[v] - a[v] > margin)
            t1, t2 = a.tt, b.tt
            if np.isfinite(t1) and np.isfinite(t2):
                d = (t2 - t1) if swap else 0.0
                if swap:
                    swaps += 1
                    if t2 > t1 + 1e-9:
                        fix += 1
                    elif t2 < t1 - 1e-9:
                        brk += 1
                dtt.append(d)
                newtt.append(t2 if swap else t1)
        out[v] = dict(swaps=swaps, fix=fix, breaks=brk,
                      d_tt=float(np.nanmean(dtt)) if dtt else float("nan"),
                      new_tt=float(np.nanmean(newtt)) if newtt else float("nan"))
        lines.append(f"{v:9s} swaps {swaps:3d}  fix {fix:3d}  brk {brk:3d}  "
                     f"mean dTT {out[v]['d_tt']:+.4f}  top-1 TT {out[v]['new_tt']:.4f}")
    # within-query agreement of rev with TT among the five
    for v in variants:
        rhos = []
        for key, g in df.groupby("key"):
            gg = g[np.isfinite(g[v]) & np.isfinite(g.tt)]
            if len(gg) >= 3 and gg.tt.nunique() > 1 and gg[v].nunique() > 1:
                rhos.append(float(pd.Series(gg[v]).rank().corr(pd.Series(gg.tt).rank())))
        out[v]["rho_tt"] = float(np.nanmedian(rhos)) if rhos else float("nan")
        lines.append(f"{v:9s} median spearman(rev, TT) over ranks 1-5: {out[v]['rho_tt']:+.3f} (n {len(rhos)})")
    return dict(lines=lines, **out)


if __name__ == "__main__":
    main()
