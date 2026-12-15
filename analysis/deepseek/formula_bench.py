"""TASK_FORMULA bench: SIRIUS-style fragment-subformula formula prediction on the deep tier.

For each of the 100 held-out timsTOF class-3 truths (big_depth population):
  1. take the exact +-10 ppm PubChem window (same rows as big_depth_bench.py);
  2. compute each stored structure's molecular formula (RDKit) and the sanpier model score;
  3. reduce to one entry per raw PubChem key (max model score), keeping its formula;
  4. score every distinct *candidate formula* with a cheap SIRIUS-like fragment explanation score:
       peaks of the molecule's [M+H]+ / [M-H]- spectra are neutralised by the adduct shift and a
       peak is explained by formula F if it matches any sub-formula of F within max(3 mDa, 10 ppm);
       raw score = sum(explained intensity)/sum(intensity),
       adjusted score = raw - null coverage (uniform random peaks over the same neutral-mass range);
  5. measure the truth formula's rank among candidate formulas (top-1 / top-3);
  6. measure the truth's rank inside the tier restricted to the predicted top-1 / top-3 formulas,
     and inside its own (oracle) formula group, under the model and the frozen blend.

Output: work/formula_bench.json (per-molecule scalars) and work/formula_keys.parquet
(per-key rows for the truth-formula group, for auditing).
"""
from __future__ import annotations

import itertools
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
BUNDLE = ROOT / "ext/sanpier__casmi-spectrum-model-v1"
PPM = 10.0
POP_LAM = 0.15
FRAG_PPM = 10.0
MIN_TOL = 3e-3
_W = {}

MONO = {"C": 12.0, "H": 1.0078250319, "N": 14.0030740052, "O": 15.9949146221, "P": 30.97376151,
        "S": 31.97207069, "F": 18.99840320, "Cl": 34.96885271, "Br": 78.9183376, "I": 126.904468,
        "Si": 27.9769265}
PROTON = 1.007276466812
SHIFT = {"[M+H]+": PROTON, "[M-H]-": -PROTON}


def parse_formula(f):
    d = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return d


_GRID = {}


def heavy_grid(f):
    """All non-H sub-formula heavy masses of formula f (counts <= f), and H max."""
    if f in _GRID:
        return _GRID[f]
    d = parse_formula(f)
    els = [e for e in d if e != "H"]
    if not els:
        _GRID[f] = (np.zeros(1), d.get("H", 0))
        return _GRID[f]
    grids = np.array(list(itertools.product(*[range(d[e] + 1) for e in els])), dtype=np.int32)
    gm = grids @ np.array([MONO[e] for e in els], np.float64)
    _GRID[f] = (gm, d.get("H", 0))
    return _GRID[f]


def explain_score(formula, spectra, n_null=200):
    """SIRIUS-like fragment explanation score for one candidate formula."""
    gm, hmax = heavy_grid(formula)
    mh = MONO["H"]
    raw, null, n_used = 0.0, 0.0, 0
    for s in spectra:
        shift = SHIFT.get(str(s["adduct"]))
        if shift is None:
            continue
        mz = np.asarray(s["mzs"], float)
        it = np.asarray(s["intensities"], float)
        prec = float(s["precursor_mz"])
        k = (mz < prec - 0.5) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
        mz, it = mz[k], it[k]
        if len(it) < 3:
            continue
        if len(it) > 60:
            o = np.argsort(it)[-60:]
            mz, it = mz[o], it[o]
        it = it / it.max()
        neutral = mz - shift
        tol = np.maximum(MIN_TOL, mz * FRAG_PPM * 1e-6)
        wsum = it.sum()

        def frac_explained(neu, tol_):
            h = np.rint((neu[:, None] - gm[None, :]) / mh)
            ok = (h >= 0) & (h <= hmax)
            err = np.abs(gm[None, :] + h * mh - neu[:, None])
            ok &= err <= tol_[:, None]
            return ok.any(1)

        ex = frac_explained(neutral, tol)
        raw += float((it * ex).sum() / wsum)
        # null: uniform random neutral masses over the observed span
        lo, hi = float(neutral.min()), float(neutral.max())
        if hi > lo:
            rng = np.random.default_rng(12345)
            rnd = rng.uniform(lo, hi, n_null)
            rtol = np.maximum(MIN_TOL, (rnd + shift) * FRAG_PPM * 1e-6)
            null += float(frac_explained(rnd, rtol).mean())
        n_used += 1
    if not n_used:
        return None
    return dict(raw=raw / n_used, adj=(raw - null) / n_used, n_spec=n_used)


def _init():
    sys.path.insert(0, str(BUNDLE))
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import torch
    from features import metadata, peaks
    from model import SpectrumCandidateModel

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    _W.update(torch=torch, Chem=Chem, calc=CalcMolFormula,
              gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
              peaks=peaks, metadata=metadata)
    cfg = json.loads((BUNDLE / "config.json").read_text())
    model = SpectrumCandidateModel(cfg)
    obj = torch.load(BUNDLE / "best_validation_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    _W.update(cfg=cfg, model=model)
    _W.update(mass=np.load(PC / "pc_mass.npy", mmap_mode="r"),
              off=np.load(PC / "pc_off.npy", mmap_mode="r"),
              buf=np.load(PC / "pc_smiles.npy", mmap_mode="r"),
              ik=np.load(POP / "pc_ik14.npy", mmap_mode="r"),
              ls=np.load(POP / "pc_lsid.npy", mmap_mode="r"),
              lp=np.load(POP / "pc_lpmid.npy", mmap_mode="r"))


def _window(target):
    mass, off, buf = _W["mass"], _W["off"], _W["buf"]
    tol = target * PPM * 1e-6
    lo = int(np.searchsorted(mass, target - tol, "left"))
    hi = int(np.searchsorted(mass, target + tol, "right"))
    if hi <= lo:
        return lo, hi, []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return lo, hi, [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def _rank_from(scores, keys, truth_key):
    order = sorted(range(len(keys)), key=lambda i: (-scores[i], keys[i]))
    for r, i in enumerate(order, 1):
        if keys[i] == truth_key:
            return r
    return None


def job(task):
    t0 = time.time()
    key, truth_formula, mass, spectra = task
    torch = _W["torch"]
    lo, hi, smis = _window(float(mass))
    if not smis:
        return dict(key=key, error="empty window")
    ik = _W["ik"]
    keys_row = [ik[lo + i].decode("ascii", "ignore") for i in range(len(smis))]
    pop_row = np.asarray(_W["ls"][lo:hi], np.float64) + np.asarray(_W["lp"][lo:hi], np.float64)

    # ---- model scores (same as big_depth_bench) ----
    cfg, model = _W["cfg"], _W["model"]
    p_records = []
    for s in spectra[:3]:
        p, n = _W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = _W["metadata"](s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""),
                              s.get("collision_energy"))
        p_records.append((p, n, m, a))
    with torch.inference_mode():
        zs, ps = [], []
        for start in range(0, len(p_records), 64):
            b = p_records[start:start + 64]
            t = [torch.as_tensor(np.array([r[j] for r in b])) for j in range(4)]
            z, p = model.encode_spectra(t[0].float(), t[1].long(), t[2].float(), t[3].long())
            zs.append(z)
            ps.append(p)
        zq = torch.cat(zs).mean(0)
        pq = torch.cat(ps).mean(0)

    # ---- per-row formula + fingerprint ----
    Chem, gen, calc = _W["Chem"], _W["gen"], _W["calc"]
    n_rows = len(smis)
    E = np.zeros((n_rows, cfg["fp_bits"]), np.float32)
    ok = np.zeros(n_rows, bool)
    forms = [None] * n_rows
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        forms[i] = calc(mol)
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        ok[i] = True
    scores = np.full(n_rows, -np.inf, np.float64)
    with torch.inference_mode():
        for start in range(0, n_rows, 1024):
            ix = np.where(ok[start:start + 1024])[0] + start
            if not len(ix):
                continue
            fp = torch.as_tensor(E[ix], dtype=torch.float32)
            s = (model.encode_molecules(fp) @ zq) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (fp @ pq) / cfg["fp_bits"]
            scores[ix] = s.cpu().numpy()

    # ---- dedupe by raw key: max model score, formula of the best row ----
    best = {}
    for i, k in enumerate(keys_row):
        if not ok[i] or forms[i] is None:
            continue
        if k not in best or scores[i] > best[k][0]:
            best[k] = (float(scores[i]), forms[i], float(pop_row[i]))
    if key not in best:
        return dict(key=key, error="truth not resolved", n_rows=n_rows)
    keys = list(best)
    sc = np.array([best[k][0] for k in keys])
    fm = np.array([best[k][1] for k in keys], dtype=object)
    pp = np.array([best[k][2] for k in keys])
    mu, sd = float(sc.mean()), float(sc.std() + 1e-9)
    blend = (sc - mu) / sd + POP_LAM * pp

    # ---- formula predictor ----
    uniq_f = sorted(set(fm))
    fsc = {}
    for f in uniq_f:
        r = explain_score(f, spectra)
        fsc[f] = r if r else dict(raw=-1.0, adj=-1.0, n_spec=0)
    order_f = sorted(uniq_f, key=lambda f: (-fsc[f]["adj"], f))
    f_rank_raw = sorted(uniq_f, key=lambda f: (-fsc[f]["raw"], f))
    truth_f = str(fm[keys.index(key)])

    def restr_rank(pred_set, score_vec):
        m = np.array([f in pred_set for f in fm])
        if not m[keys.index(key)]:
            return None, int(m.sum())
        ix = np.where(m)[0]
        order = sorted(ix, key=lambda i: (-score_vec[i], keys[i]))
        for r, i in enumerate(order, 1):
            if keys[i] == key:
                return r, int(m.sum())
        return None, int(m.sum())

    def rank_within(mask_f, score_vec):
        m = np.array([f == mask_f for f in fm])
        ix = np.where(m)[0]
        order = sorted(ix, key=lambda i: (-score_vec[i], keys[i]))
        for r, i in enumerate(order, 1):
            if keys[i] == key:
                return r, int(m.sum())
        return None, int(m.sum())

    top1 = set(order_f[:1])
    top3 = set(order_f[:3])
    out = dict(key=key, n_rows=n_rows, n_keys=len(keys), n_formulas=len(uniq_f),
               truth_formula=truth_f,
               f_rank_adj=order_f.index(truth_f) + 1,
               f_rank_raw=f_rank_raw.index(truth_f) + 1,
               n_truth_keys=int((fm == truth_f).sum()),
               rank_model_all=_rank_from(sc, keys, key),
               rank_blend_all=_rank_from(blend, keys, key),
               rank_pop_all=_rank_from(pp, keys, key))
    out["rank_model_truthformula"], _ = rank_within(truth_f, sc)
    out["rank_blend_truthformula"], _ = rank_within(truth_f, blend)
    out["rank_pop_truthformula"], _ = rank_within(truth_f, pp)
    out["rank_model_top1"], out["n_top1"] = restr_rank(top1, sc)
    out["rank_model_top3"], out["n_top3"] = restr_rank(top3, sc)
    out["rank_blend_top1"], _ = restr_rank(top1, blend)
    out["rank_blend_top3"], _ = restr_rank(top3, blend)
    out["formula_scores"] = {f: round(fsc[f]["adj"], 4) for f in uniq_f}
    out["secs"] = round(time.time() - t0, 2)
    out["_keys"] = keys
    out["_fm"] = fm.tolist()
    out["_sc"] = sc.tolist()
    out["_pp"] = pp.tolist()
    if len(keys) > 40000:  # keep the artifact small; truth-formula group is what matters
        out["_keys"] = None
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="formula_bench.json")
    args = ap.parse_args()
    ap_lim = args.limit
    pop = pd.read_parquet(W / "big_depth_population.parquet")
    win = pd.read_parquet(W / "big_depth_windows.parquet").set_index("key")
    sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
    tr = pd.read_parquet(ROOT / "data/train.parquet",
                         columns=["inchikey14", "molecular_formula", "ms2_mzs"],
                         filters=[("inchikey14", "in", pop.key.tolist())])
    tr["inchikey14"] = tr.inchikey14.astype(str)
    tf = tr.groupby("inchikey14").molecular_formula.agg(lambda v: v.iloc[0]).to_dict()
    spcols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
              "ms2_mzs", "ms2_normalized_intensities"]
    sp = sp[spcols].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
    tasks = [(str(r.key), tf[str(r.key)], float(r.mass), by[str(r.key)])
             for r in pop.itertuples(index=False) if str(r.key) in by and str(r.key) in tf
             and str(r.key) in win.index]
    if ap_lim:
        tasks = tasks[:ap_lim]
    print("tasks", len(tasks), flush=True)
    t0 = time.time()
    with Pool(8, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=1)
    print("wall", round(time.time() - t0, 1))
    keep = []
    for r in res:
        if "_keys" in r:
            r.pop("_keys"), r.pop("_fm"), r.pop("_sc"), r.pop("_pp")
        keep.append(r)
    (W / "formula_bench.json").write_text(json.dumps(dict(n=len(keep), rows=keep), indent=2),
                                          encoding="utf-8")
    df = pd.DataFrame(keep)
    print(df.head(20).to_string())
    print("saved", W / "formula_bench.json")


if __name__ == "__main__":
    main()
