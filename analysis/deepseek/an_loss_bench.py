"""AN_LOSS bench: neutral-loss substructure gates on the big_depth bench.

Per molecule (100 held-out timsTOF class-3 truths):
  - detect losses in its timsTOF spectra (per-loss floor fitted on train)
  - base_order = frozen v66 model top-25 in the +/-10 ppm tier window
  - analog order from the neighbor parquet (warm / cold / colder lists)
  - arms:
      ship   = shipped analog cell (k5_246810_pow4): 5 new keys at 2,4,6,8,10
      g1     = demote deployed-25 candidates missing a substructure of a fired loss
      g2     = demote analog-order candidates the same way before slot choice
      g1g2   = both
      g1base = gate on the pure base-25 (diagnostic, no analog)
      rev    = reverse arm: demote candidates HAVING a SMARTS whose loss is clearly
               absent; enabled per loss from the train fit curve
Paired bootstrap vs `ship` (MRR@25 and mrr5, 4000 draws, seed 7).

Run: py -3.14 -X utf8 analysis/deepseek/an_loss_bench.py --workers 6
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek"
sys.path.insert(0, str(WORK))
import analog_bench as ab
from an_loss_trainfit import LOSSES, PATT, adduct_shift

PPM = 10.0
LMASS = np.array([m for _, m, _ in LOSSES], np.float64)
LTOL = LMASS * PPM * 1e-6
POS = (2, 4, 6, 8, 10)
_N = {}


def _init(fit_path):
    ab._init()
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    _N["Chem"] = Chem
    _N["patt"] = {k: Chem.MolFromSmarts(v) for k, v in PATT.items()}
    fit = json.loads(Path(fit_path).read_text(encoding="utf-8"))
    kept, rev = {}, {}
    for n, _, _ in LOSSES:
        c = fit["curve"][n]
        pick = c.get("pick")
        if pick is None:
            continue
        kept[n] = pick["floor"]
        # reverse arm enablement at the pick floor: demote has-candidates when the
        # loss is absent; wrong when the molecule truly has the substructure.
        # error rate of that demotion = P(has | not fired)
        nf = c["n_mols"] - pick["fired"]
        has_not_fired = c["n_has"] - pick["tp"]
        err = has_not_fired / nf if nf else 1.0
        if err <= 0.05 and pick["recall"] is not None and pick["recall"] >= 0.30:
            rev[n] = dict(floor=pick["floor"], err=err)
    _N["kept"] = kept
    _N["rev"] = rev
    _N["lidx"] = {n: j for j, (n, _, _) in enumerate(LOSSES)}
    print("kept losses", kept, flush=True)
    print("reverse losses", rev, flush=True)


def detect_losses(spectra):
    """max relative intensity per loss across all usable spectra of the molecule."""
    mrl = np.zeros(len(LOSSES), np.float64)
    for s in spectra:
        sh = adduct_shift(s["adduct"], s.get("neutral", 0.0))
        if sh is None:
            continue
        eff = float(s["precursor_mz"]) - sh
        mz = np.asarray(s["mzs"], np.float64)
        it = np.asarray(s["intensities"], np.float64)
        mx = it.max()
        if mx <= 0 or not len(mz):
            continue
        rel = it / mx
        losses = eff - mz
        match = np.abs(losses[:, None] - LMASS[None, :]) <= LTOL[None, :]
        hit = match.any(0)
        if not hit.any():
            continue
        for j in np.where(hit)[0]:
            v = rel[match[:, j]].max()
            if v > mrl[j]:
                mrl[j] = v
    return mrl


def dedup_order(keys, scores):
    best = {}
    for i, k in enumerate(keys):
        v = float(scores[i])
        if not np.isfinite(v):
            continue
        if k not in best or v > best[k]:
            best[k] = v
    return sorted(best, key=lambda k: (-best[k], k))


def merge_list(base, new, positions):
    """The shipped cell's merge: new[j] at 1-based positions[j], base fills the rest, cap 25."""
    out, ib, j = [], 0, 0
    npos = min(len(new), len(positions))
    for pos in range(1, 26):
        if j < npos and positions[j] == pos:
            out.append(new[j])
            j += 1
        elif ib < len(base):
            out.append(base[ib])
            ib += 1
        else:
            break
    return out


def stable_demote(keys, dem):
    if not dem:
        return list(keys)
    return [k for k in keys if k not in dem] + [k for k in keys if k in dem]


def job(task):
    t0 = time.time()
    key, mass, spectra, anchors_by_nb = task
    Chem = _N["Chem"]
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window")
    keys = [ab._W["ik"][lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    keys_arr = np.asarray(keys)
    keys_set = set(keys)

    # ---- loss detection on the query spectra ----
    for s in spectra:
        s["neutral"] = float(mass)
    mrl = detect_losses(spectra)
    kept, lidx = _N["kept"], _N["lidx"]
    fired = {n for n, fl in kept.items() if mrl[lidx[n]] > fl}
    rev_fired = {n for n, cfg_r in _N["rev"].items() if mrl[lidx[n]] <= cfg_r["floor"]}

    # ---- model scores -> base order (identical arithmetic to analog_variants.job) ----
    torch = ab._W["torch"]
    cfg = ab._W["cfg"]
    model = ab._W["model"]
    p_records = []
    for s in spectra[:3]:
        p, n = ab._W["peaks"](s["mzs"], s["intensities"], s["precursor_mz"], cfg["max_peaks"])
        m, a = ab._W["metadata"](s["precursor_mz"], s.get("adduct", ""), s.get("ionization_mode", ""),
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

    E = np.zeros((n_rows, cfg["fp_bits"]), np.float32)
    ok = np.zeros(n_rows, bool)
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = ab._W["gen"].GetFingerprintAsNumPy(mol)
        ok[i] = True
    if key not in keys_set:
        return dict(key=key, error="truth absent", n_rows=n_rows)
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
    base_order = dedup_order(keys, scores)[:25]

    # ---- SMARTS presence per candidate key (lazy, cached per job) ----
    sm_cache = {}

    def key_smarts(k):
        has = sm_cache.get(k)
        if has is not None:
            return has
        idxs = np.where(keys_arr == k)[0][:4]
        has = set()
        for i in idxs:
            mol = Chem.MolFromSmiles(smis[i])
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            for name, p in _N["patt"].items():
                if mol.HasSubstructMatch(p):
                    has.add(name)
        sm_cache[k] = has
        return has

    loss_smarts = {n: set(sm_keys) for n, _, sm_keys in LOSSES}

    def demote_key(k, lost):
        has = key_smarts(k)
        for n in lost:
            if not (loss_smarts[n] & has):
                return True
        return False

    out = dict(key=key, n_rows=n_rows, fired=sorted(fired), rev_fired=sorted(rev_fired),
               mrl={n: float(mrl[lidx[n]]) for n in kept},
               base=base_order, secs=round(time.time() - t0, 1))

    # truth diagnostics
    t_has = key_smarts(key)
    out["truth_smarts"] = sorted(t_has)
    out["truth_demoted_fired"] = sorted(n for n in fired if not (loss_smarts[n] & t_has))
    out["truth_demoted_rev"] = sorted(n for n in rev_fired if (loss_smarts[n] & t_has))

    # ---- per neighbor-variant arms ----
    for tag, anchors in anchors_by_nb.items():
        A = np.zeros((len(anchors), cfg["fp_bits"]), np.float32)
        raw_w = np.zeros(len(anchors), np.float64)
        aok = np.zeros(len(anchors), bool)
        for j, (smi, mc) in enumerate(anchors):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            A[j] = ab._W["gen"].GetFingerprintAsNumPy(mol)
            raw_w[j] = max(0.0, float(mc))
            aok[j] = True
        A, raw_w = A[aok], raw_w[aok]
        out[f"n_analog_{tag}"] = len(A)
        cand = []
        if len(A):
            sumE = E.sum(1, dtype=np.float64)
            sumA = A.sum(1, dtype=np.float64)
            ix = np.where(ok)[0]
            inter = E[ix] @ A.T
            T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)
            sv = raw_w ** 4
            order = np.argsort(-sv, kind="stable")
            cols = order[:5]
            amax = np.zeros(n_rows)
            amax[ix] = (T[:, cols] * sv[None, cols]).max(1)
            amax[~ok] = -np.inf
            cand = dedup_order(keys, amax)
        base_set = set(base_order)
        new = [c for c in cand if c not in base_set]
        ship = merge_list(base_order, new[:5], POS)

        arms = {"ship": ship}
        # g1: demote inside the deployed 25
        dem = {k for k in ship if demote_key(k, fired)}
        arms["g1"] = stable_demote(ship, dem)
        out[f"n_dem_ship_{tag}"] = len(dem)
        # g2: demote in the analog order before slot choice
        dem_c = {k for k in cand[:500] if demote_key(k, fired)}
        cand_g2 = [k for k in cand if k not in dem_c] + [k for k in cand if k in dem_c]
        new2 = [c for c in cand_g2 if c not in base_set]
        arms["g2"] = merge_list(base_order, new2[:5], POS)
        out[f"n_dem_cand_{tag}"] = len(dem_c)
        out[f"slots_changed_{tag}"] = int(new2[:5] != new[:5])
        # g1g2
        dem3 = {k for k in arms["g2"] if demote_key(k, fired)}
        arms["g1g2"] = stable_demote(arms["g2"], dem3)
        # g1base: gate on the pure base list (diagnostic)
        demb = {k for k in base_order if demote_key(k, fired)}
        arms["g1base"] = stable_demote(base_order, demb)
        # reverse arm: demote candidates having a SMARTS of an absent loss
        if _N["rev"]:
            demr = {k for k in ship
                    if any(loss_smarts[n] & key_smarts(k) for n in rev_fired)}
            arms["rev"] = stable_demote(ship, demr)
            out[f"n_dem_rev_{tag}"] = len(demr)
        # mechanism oracle (diagnostic, NOT deployable): perfect detection at any
        # intensity (mrl>0) + perfect chemistry: demote candidates whose substructure
        # profile differs from the truth's on every matched loss. No match -> ship list.
        matched = [n for n, _ in kept.items() if mrl[lidx[n]] > 0]
        tprof = {n: bool(loss_smarts[n] & t_has) for n in matched}
        demo = set()
        for k in ship:
            kprof = {n: bool(loss_smarts[n] & key_smarts(k)) for n in matched}
            if any(kprof[n] != tprof[n] for n in matched):
                demo.add(k)
        arms["oracle"] = stable_demote(ship, demo)
        out[f"n_dem_oracle_{tag}"] = len(demo)
        # full-sheet oracle: same, over ALL ten losses of the sheet at mrl>0
        matched10 = [n for n, _, _ in LOSSES if mrl[lidx[n]] > 0]
        tprof = {n: bool(loss_smarts[n] & t_has) for n in matched10}
        demo = set()
        for k in ship:
            kprof = {n: bool(loss_smarts[n] & key_smarts(k)) for n in matched10}
            if any(kprof[n] != tprof[n] for n in matched10):
                demo.add(k)
        arms["oracle10"] = stable_demote(ship, demo)
        out[f"n_dem_oracle10_{tag}"] = len(demo)
        # perfect-detection forward oracle: the deployable rule (demote candidates
        # lacking the SMARTS of a fired loss) with detection assumed perfect - a loss
        # fires iff the truth's structure truly has its SMARTS (spurious fires gone).
        true_losses = [n for n in matched10 if tprof[n]]
        demof = set()
        for k in ship:
            if any(not (loss_smarts[n] & key_smarts(k)) for n in true_losses):
                demof.add(k)
        arms["oracledet"] = stable_demote(ship, demof)
        out[f"n_dem_oracledet_{tag}"] = len(demof)

        for name, lst in arms.items():
            out[f"rank_{name}_{tag}"] = (lst.index(key) + 1) if key in lst else None
        out[f"rank_base_{tag}"] = (base_order.index(key) + 1) if key in base_order else None

    out["secs"] = round(time.time() - t0, 1)
    print("done", key, n_rows, sorted(fired), out["secs"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fit", default="an_loss_trainfit.json")
    ap.add_argument("--out", default="an_loss_bench.json")
    a = ap.parse_args()

    pop = pd.read_parquet(WORK / "work/big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "work/big_depth_tims_spectra.parquet")
    cols = ["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            "ms2_mzs", "ms2_normalized_intensities"]
    sp = sp[cols].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities,
            precursor_mz=float(r.precursor_mz), adduct=r.adduct,
            ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))

    nbs = {
        "warm": "work/analog_var_neighbors_2ad.parquet",
        "cold": "work/an_cold_enveda_neighbors.parquet",
        "colder": "work/an_cold2_neighbors.parquet",
    }
    ana = {tag: {} for tag in nbs}
    for tag, f in nbs.items():
        nb = pd.read_parquet(WORK / f)
        for r in nb.itertuples(index=False):
            ana[tag].setdefault(str(r.key), []).append((str(r.smiles), float(r.modcos)))

    tasks = []
    for r in pop.itertuples(index=False):
        k = str(r.key)
        if k not in by:
            continue
        tasks.append((k, float(r.mass), by[k], {tag: ana[tag].get(k, []) for tag in nbs}))
    print("tasks", len(tasks), "workers", a.workers, flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(str(WORK / "work" / a.fit),)) as P:
        res = P.map(job, tasks, chunksize=1)
    df = pd.DataFrame(res)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())
    print("wall", round(time.time() - t0, 1), flush=True)

    rank_cols = [c for c in df.columns if c.startswith("rank_")]
    wide = df[["key"] + rank_cols].copy()
    rng = np.random.default_rng(7)
    n = len(wide)
    idx = rng.integers(0, n, (4000, n))
    summary, boots = {}, {}
    print("\nper arm vs ship (paired bootstrap, 4000 draws)")
    for tag in nbs:
        c = f"rank_ship_{tag}"
        base = wide[c].astype(float).fillna(1e6).values
        b25 = np.where(base <= 25, 1.0 / np.maximum(base, 1), 0.0)
        b5 = np.where(base <= 5, 1.0 / (2 * np.maximum(base, 1)), 0.0)
        summary[f"ship|{tag}"] = dict(mrr25=float(b25.mean()), mrr5=float(b5.mean()),
                                      top1=float((base == 1).mean()), top5=float((base <= 5).mean()),
                                      top25=float((base <= 25).mean()))
        print(f"  ship     {tag:6s} mrr25 {b25.mean():.5f}  mrr5 {b5.mean():.5f}")
        if f"rank_base_{tag}" in wide:
            rb = wide[f"rank_base_{tag}"].astype(float).fillna(1e6).values
            print(f"  base     {tag:6s} mrr25 {np.where(rb<=25,1/np.maximum(rb,1),0).mean():.5f}  "
                  f"mrr5 {np.where(rb<=5,1/(2*np.maximum(rb,1)),0).mean():.5f}")
        for arm in ["g1", "g2", "g1g2", "g1base", "rev", "oracle", "oracle10", "oracledet"]:
            cc = f"rank_{arm}_{tag}"
            if cc not in wide:
                continue
            r = wide[cc].astype(float).fillna(1e6).values
            m25 = np.where(r <= 25, 1.0 / np.maximum(r, 1), 0.0)
            m5 = np.where(r <= 5, 1.0 / (2 * np.maximum(r, 1)), 0.0)
            d25 = (m25[idx] - b25[idx]).mean(1)
            d5 = (m5[idx] - b5[idx]).mean(1)
            boots[f"{arm}|{tag}"] = dict(
                d_mrr25=float(m25.mean() - b25.mean()),
                lo25=float(np.quantile(d25, 0.025)), hi25=float(np.quantile(d25, 0.975)),
                d_mrr5=float(m5.mean() - b5.mean()),
                lo5=float(np.quantile(d5, 0.025)), hi5=float(np.quantile(d5, 0.975)),
                p_le0_25=float((d25 <= 0).mean()))
            print(f"  {arm:8s} {tag:6s} mrr25 {m25.mean():.5f} (d {m25.mean()-b25.mean():+.5f} "
                  f"[{np.quantile(d25,0.025):+.5f},{np.quantile(d25,0.975):+.5f}])  "
                  f"mrr5 {m5.mean():.5f} (d {m5.mean()-b5.mean():+.5f} "
                  f"[{np.quantile(d5,0.025):+.5f},{np.quantile(d5,0.975):+.5f}])")

    # fire/demote rates
    rates = {}
    for tag in nbs:
        c = f"n_dem_ship_{tag}"
        if c in df:
            rates[f"dem_ship_{tag}"] = dict(mean=float(df[c].mean()),
                                            fired_mols=int((df[c] > 0).sum()))
        c = f"n_dem_cand_{tag}"
        if c in df:
            rates[f"dem_cand_{tag}"] = dict(mean=float(df[c].mean()),
                                            fired_mols=int((df[c] > 0).sum()))
        c = f"n_dem_rev_{tag}"
        if c in df:
            rates[f"dem_rev_{tag}"] = dict(mean=float(df[c].mean()),
                                           fired_mols=int((df[c] > 0).sum()))
        c = f"slots_changed_{tag}"
        if c in df:
            rates[f"slots_changed_{tag}"] = int(df[c].sum())
        c = f"n_dem_oracle_{tag}"
        if c in df:
            rates[f"dem_oracle_{tag}"] = dict(mean=float(df[c].mean()),
                                              fired_mols=int((df[c] > 0).sum()))
        c = f"n_dem_oracle10_{tag}"
        if c in df:
            rates[f"dem_oracle10_{tag}"] = dict(mean=float(df[c].mean()),
                                                fired_mols=int((df[c] > 0).sum()))
        c = f"n_dem_oracledet_{tag}"
        if c in df:
            rates[f"dem_oracledet_{tag}"] = dict(mean=float(df[c].mean()),
                                                 fired_mols=int((df[c] > 0).sum()))
    fired_counts = df.fired.apply(len) if "fired" in df else None
    if fired_counts is not None:
        rates["fired_losses_per_mol"] = dict(mean=float(fired_counts.mean()),
                                             any_fired=int((fired_counts > 0).sum()))
    print("\nfire/demote rates", json.dumps(rates, indent=1))

    diag_cols = ["key", "fired", "rev_fired", "truth_smarts", "truth_demoted_fired",
                 "truth_demoted_rev", "mrl", "base"] + \
                [c for c in df.columns if c.startswith("n_dem") or c.startswith("n_analog")]
    diag = df[diag_cols].to_dict("records")
    out = dict(n_tasks=n, wall_secs=time.time() - t0, workers=a.workers,
               summary=summary, boots=boots, rates=rates,
               rows=wide.to_dict("records"), diag=diag)
    (WORK / "work" / a.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("saved", WORK / "work" / a.out)


if __name__ == "__main__":
    main()
