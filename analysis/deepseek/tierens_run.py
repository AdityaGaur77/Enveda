"""TIERENS scoring: rank each molecule's full PubChem +/-10 ppm tier window with 4 local scorers.

  sanpier  ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt (published baseline)
  fpnet    the DEPLOYED tier scorer: fold-safe FPNet bank (v3 fpnet_0+fpnet_1 + v4b fpnet_0 as fold-0),
           f.z = selected-bit fingerprint . z(molecule logits)   [probe_core2.molecule_logits, scale 1.5]
  v80      analysis/probes/.../ours_bundle/final_model.pt (popwenman v80, the deployed 3rd VT scorer)
  nn2s1    work/nn2/s1/casmi_spectrum_model_ours_v2/final_model.pt (our bgunshui-recipe retrain; stand-in
           for the attached bgunshui scorer-v2 / ishankarnick x1full, which kz mounts as Kaggle datasets
           and are not on this disk)

Run: py -3.14 -X utf8 analysis/deepseek/tierens_run.py score --workers 10
Then: py -3.14 -X utf8 analysis/deepseek/tierens_analyze.py
"""
import importlib.util
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
PC = ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier"
POP = ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
VTCH = ROOT / "analysis/probes/work/run_pool_rerun_e004/vt_channel"
PPM = 10.0
W = {}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _init():
    sys.path.insert(0, str(VTCH))
    sys.path.insert(0, str(ROOT / "ext/ahmedberatozer__casmi26-v3-models/code"))
    from rdkit import Chem, RDLogger
    import torch
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    W["torch"] = torch
    W["Chem"] = Chem
    kf = _load_module("vt_kit_features", VTCH / "vt_kit_features.py")
    km = _load_module("vt_kit_model", VTCH / "vt_kit_model.py")
    W["kf"], W["km"] = kf, km
    W["kit"] = {}
    for tag, d in (("sanpier", ROOT / "ext/sanpier__casmi-spectrum-model-v1"),
                   ("v80", ROOT / "analysis/probes/work/run_pool_rerun_e004/ours_bundle"),
                   ("nn2s1", ROOT / "work/nn2/s1/casmi_spectrum_model_ours_v2")):
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").is_file() \
            else json.loads((d / "config_used.json").read_text())
        net = km.SpectrumCandidateModel(cfg)
        sd = torch.load(d / "final_model.pt", map_location="cpu", weights_only=True)["state_dict"]
        net.load_state_dict(sd)
        net.eval()
        W["kit"][tag] = (net, cfg)
    from casmi import fpnet
    bits = np.load(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/fp_bits.npy")
    v3 = ROOT / "ext/ahmedberatozer__casmi26-v3-models"
    fold0 = ROOT / "ext/ahmedberatozer__casmi26-v4b-models/fpnet_0.pt"
    ck = torch.load(fold0, map_location="cpu", weights_only=False)
    assert ck.get("nbits") == len(bits), (ck.get("nbits"), len(bits))
    W["bank"] = fpnet.ModelBank([v3 / "fpnet_0.pt", v3 / "fpnet_1.pt", fold0], device="cpu")
    W["bits"] = bits
    W["vc"] = _load_module("dec_vt_core", ROOT / "ref_notebooks/dec_vt_core.py")
    W["mass"] = np.load(PC / "pc_mass.npy", mmap_mode="r")
    W["off"] = np.load(PC / "pc_off.npy", mmap_mode="r")
    W["buf"] = np.load(PC / "pc_smiles.npy", mmap_mode="r")
    W["ik"] = np.load(POP / "pc_ik14.npy", mmap_mode="r")
    W["ls"] = np.load(POP / "pc_lsid.npy", mmap_mode="r")
    W["lp"] = np.load(POP / "pc_lpmid.npy", mmap_mode="r")


def _window(target):
    mass, off, buf = W["mass"], W["off"], W["buf"]
    tol = target * PPM * 1e-6
    lo = int(np.searchsorted(mass, target - tol, "left"))
    hi = int(np.searchsorted(mass, target + tol, "right"))
    if hi <= lo:
        return lo, hi, []
    o = np.asarray(off[lo:hi + 1], np.int64)
    raw = bytes(buf[o[0]:o[-1]])
    base = o[0]
    return lo, hi, [raw[o[i] - base:o[i + 1] - base].decode("ascii", "ignore") for i in range(hi - lo)]


def job(task):
    t0 = time.time()
    key, mass, spectra = task
    torch, kf = W["torch"], W["kf"]
    lo, hi, smis = _window(float(mass))
    n = len(smis)
    if not n:
        return dict(key=key, error="empty window")
    keys = [W["ik"][lo + i].decode("ascii", "ignore") for i in range(n)]
    if key not in keys:
        return dict(key=key, error="truth absent", n_rows=n)
    pop = np.asarray(W["ls"][lo:hi], np.float64) + np.asarray(W["lp"][lo:hi], np.float64)

    scores = {}
    E = np.zeros((n, 2048), np.uint8)
    ok = np.zeros(n, bool)
    for i, s in enumerate(smis):
        try:
            fp = kf.structure(s, 2048)
        except Exception:
            fp = None
        if fp is not None:
            E[i] = fp[-1] if isinstance(fp, tuple) else fp
            ok[i] = True
    import torch as T
    F32 = T.as_tensor(E, dtype=torch.float32)
    ix = np.where(ok)[0]
    for tag in ("sanpier", "v80", "nn2s1"):
        net, cfg = W["kit"][tag]
        recs = []
        for s in spectra[:3]:
            pk, npk = kf.peaks(s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
            mt, ai = kf.metadata(s["precursor_mz"], s["adduct"], s["ionization_mode"], s["collision_energy"])
            recs.append((pk, npk, mt, ai))
        TT = [T.as_tensor(np.array([r[j] for r in recs])) for j in range(4)]
        with T.inference_mode():
            zq, pq = net.encode_spectra(TT[0].float(), TT[1].long(), TT[2].float(), TT[3].long())
            zq, pq = zq.mean(0), pq.mean(0)
            sc = np.full(n, -np.inf)
            sub = F32[ix]
            v = (net.encode_molecules(sub) @ zq) / cfg["temperature"] \
                + cfg["fp_score_weight"] * (sub @ pq) / cfg["fp_bits"]
            sc[ix] = v.numpy()
        scores[tag] = sc

    from casmi import chem as C
    sd = []
    for s in spectra[:16]:
        ce = s.get("collision_energy")
        ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
        ce_arr = ce_arr[np.isfinite(ce_arr)] if len(ce_arr) else ce_arr
        sd.append(dict(mz=np.asarray(s["mzs"], float), it=np.asarray(s["intensities"], float),
                       mode=1 if s["ionization_mode"] == "positive" else -1, adduct=s["adduct"],
                       prec=float(s["precursor_mz"]),
                       ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                       ce_n=len(ce_arr) if len(ce_arr) else 1))
    z = W["vc"].molecule_logits(W["bank"], sd)
    fz = np.full(n, -np.inf)
    if z is not None:
        block = np.zeros((len(ix), len(W["bits"])), np.uint8)
        for j, i in enumerate(ix):
            fp = C.raw_fingerprint(smis[i])
            if fp is not None:
                block[j] = fp[W["bits"]]
        fz[ix] = block.astype(np.float32) @ z.astype(np.float32)
    scores["fpnet"] = fz

    out = dict(key=key, n_rows=n, secs=round(time.time() - t0, 1),
               pop=float(pop[keys.index(key)]))
    for tag, sc in scores.items():
        out[f"s_{tag}"] = sc.astype(np.float32)
    out["keys"] = keys
    return out


def main():
    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))
    tasks = [(str(r.key), float(r.mass), by[str(r.key)])
             for r in pop.itertuples(index=False) if str(r.key) in by]
    print("tasks", len(tasks), "workers 10", flush=True)
    t0 = time.time()
    with Pool(10, initializer=_init) as P:
        res = P.map(job, tasks, chunksize=1)
    errs = [r for r in res if "error" in r]
    ok = [r for r in res if "error" not in r]
    print(f"scored {len(ok)}/{len(res)} ({len(errs)} errors) in {time.time()-t0:.0f}s", flush=True)
    flat = []
    for r in ok:
        keys = r["keys"]
        for i, k in enumerate(keys):
            flat.append(dict(mid=r["key"], pck=k,
                             sanpier=r["s_sanpier"][i], fpnet=r["s_fpnet"][i],
                             v80=r["s_v80"][i], nn2s1=r["s_nn2s1"][i], pop=r["pop"]))
    df = pd.DataFrame(flat)
    df.to_parquet(WORK / "tierens_window_scores.parquet", index=False)
    json.dump(dict(scored=len(ok), errors=len(errs)),
              open(WORK / "tierens_scored.json", "w"), indent=1)
    print("wrote tierens_window_scores.parquet", df.shape)


if __name__ == "__main__":
    main()
