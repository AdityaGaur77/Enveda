"""AN-FRAG: analogue vote weighted by the substructures that explain the SHARED peaks.

Hypothesis: whole-molecule Tanimoto gives every shared peak the same credit.  If the shared peaks come
from a conserved substructure of the anchor, candidates that CONTAIN that substructure should outrank
candidates that are merely similar overall.  Per anchor j (deployed weight sv_j = modcos_j**4):

  1. match the query's deployed consensus spectrum to the anchor's library spectrum (0.01 Da bins,
     same +/-0.0101 Da rule and precursor-delta shift as `modified_cosine`),
  2. keep the 8 strongest shared bins,
  3. cut the anchor at every single bond; a piece whose neutral exact mass matches a shared bin
     (+/-0.02 Da, optional +/-1 H) explains that peak,
  4. per candidate: frac_ij = share of the anchor's explained shared intensity whose explaining
     piece the candidate CONTAINS (`HasSubstructMatch`), conf_j = explained / total shared.

Arms (all z-scored and fused with the frozen lambda grid):
  amean / amax / tmax   whole-molecule controls (must reproduce analog_deployed_w4)
  frag_mean             sv-weighted mean of frac_ij
  frag_max              max_j sv_j * frac_ij
  frag_cov              sv*conf-weighted mean of frac_ij
  gate                  Tanimoto with anchor weights sv_j * conf_j
  hybrid                sv-weighted mean of (T_ij + frac_ij) / 2

Speed: a candidate can only contain a piece of anchor j if it has any fingerprint overlap with anchor j,
so the substructure queries run only on rows with Tanimoto > 0 for that anchor.

Run:
  py -3.14 -X utf8 analysis/deepseek/an_frag_bench.py --nb analog_deployed_neighbors.parquet \
      --anchors an_frag_anchors_warm.parquet --out an_frag_warm.json --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analog_bench as ab
import an_frag_anchors as anf

WORK = ab.WORK
PROTON = 1.007276466621
H = 1.00782503223
POW = 4.0
_FRAG_MAX_PEAKS = 8
_FRAG_MIN_ATOMS = 4
_FCACHE = {}


def _fragments(smiles, max_cuts=2):
    """Cached 1- and 2-bond single-bond cleavages, as [(mol, neutral mass, heavy atoms)]."""
    key = (smiles, max_cuts)
    hit = _FCACHE.get(key)
    if hit is not None:
        return hit
    Chem = ab._W["Chem"]
    from rdkit.Chem import rdMolDescriptors
    out = []
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        Chem.RemoveStereochemistry(mol)
        n = mol.GetNumHeavyAtoms()
        seen = set()
        bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE]
        for i, b1 in enumerate(bonds):
            second = [None] if max_cuts < 2 else [None] + bonds[i + 1:]
            for b2 in second:
                idx = [b1] if b2 is None else [b1, b2]
                try:
                    pieces = Chem.GetMolFrags(Chem.FragmentOnBonds(mol, idx, addDummies=False),
                                              asMols=True, sanitizeFrags=True)
                except Exception:
                    continue
                for piece in pieces:
                    nh = piece.GetNumHeavyAtoms()
                    if nh < _FRAG_MIN_ATOMS or nh > n - 1:
                        continue
                    try:
                        smi = Chem.MolToSmiles(piece)
                        mass = float(rdMolDescriptors.CalcExactMolWt(piece))
                    except Exception:
                        continue
                    if not smi or smi in seen:
                        continue
                    seen.add(smi)
                    out.append((piece, mass, nh))
    _FCACHE[key] = out
    return out


def explain(anchor, qspec, sv):
    """[(piece mol, weight)] for shared peaks the anchor's 1/2-bond pieces can explain, plus conf.

    A shared peak is explained by a piece when (a) the piece is a fragment ion of that m/z
    (neutral exact mass = peak -/+ proton) or (b) the piece is the neutral loss of that peak
    (precursor m/z - peak m/z) -- the MAGMa-style "fragment or neutral loss" hypothesis pair.
    The most specific (largest) matching piece is kept per peak.
    """
    amz = np.asarray(anchor["mzs"], np.float64)
    aamp = np.asarray(anchor["amps"], np.float64)
    aprec = float(anchor["lprec"])
    if not len(amz) or qspec is None:
        return [], 0.0
    qmz = np.asarray(qspec[0], np.float64)
    qamp = np.asarray(qspec[1], np.float64)
    qprec = float(qspec[2])
    sign = -1.0 if str(anchor["adduct"]).endswith("+") else 1.0

    shared = {}
    for mass, weight in zip(qmz, qamp):
        for delta in (0.0, qprec - aprec):
            lo = np.searchsorted(amz, mass - delta - 0.0101)
            hi = np.searchsorted(amz, mass - delta + 0.0101, side="right")
            for k in range(lo, hi):
                mz = float(mass - delta)
                w = float(weight * aamp[k])
                key = round(mz, 3)
                if w > shared.get(key, (0.0, mz))[0]:
                    shared[key] = (w, mz)
    if not shared:
        return [], 0.0
    peaks = sorted(shared.values(), reverse=True)[:_FRAG_MAX_PEAKS]
    total = float(sum(w for w, _ in peaks))

    frags = _fragments(anchor["smiles"])
    items, explained = [], 0.0
    for w, mz in peaks:
        ion = mz + sign * PROTON          # neutral mass of the fragment ion at this m/z
        loss = aprec - mz                 # neutral mass of the complementary loss
        pick = None
        for piece, mass, nh in frags:
            hit = any(abs(mass + dh - ion) <= 0.02 for dh in (0.0, H, -H)) or abs(mass - loss) <= 0.02
            if hit and (pick is None or nh > pick[1]):
                pick = (piece, nh)
        if pick is None:
            continue
        items.append((pick[0], w * sv))
        explained += w
    return items, (explained / total if total > 0 else 0.0)


def job(task):
    t0 = time.time()
    key, truth_row, mass, rows, analogs, qspec = task
    torch = ab._W["torch"]
    Chem, gen = ab._W["Chem"], ab._W["gen"]
    lo, hi, smis = ab._window(float(mass))
    n_rows = len(smis)
    if not n_rows:
        return dict(key=key, error="empty window", secs=time.time() - t0)
    ik = ab._W["ik"]
    keys = [ik[lo + i].decode("ascii", "ignore") for i in range(n_rows)]
    pop = np.asarray(ab._W["ls"][lo:hi], np.float64) + np.asarray(ab._W["lp"][lo:hi], np.float64)

    cfg, model = ab._W["cfg"], ab._W["model"]
    p_records = []
    for s in rows[:3]:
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
    mols = [None] * n_rows
    for i, s in enumerate(smis):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        E[i] = gen.GetFingerprintAsNumPy(mol)
        mols[i] = mol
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
    t_model = time.time() - t0
    if truth_row not in keys:
        return dict(key=key, error="truth absent", n_rows=n_rows, secs=time.time() - t0)

    tidx = keys.index(truth_row)
    rank_pop, n_unique = ab._rank(pop, truth_row, keys)
    rank_model, _ = ab._rank(scores, truth_row, keys)
    finite = np.isfinite(scores)
    mu = float(scores[finite].mean()) if finite.any() else 0.0
    sd = float(scores[finite].std()) if finite.any() else 1.0
    blend = np.where(finite, (scores - mu) / (sd + 1e-9) + ab.POP_LAM * pop, -np.inf)
    rank_blend, _ = ab._rank(blend, truth_row, keys)

    # ---- neighbour fingerprints + whole-molecule control arms
    A = np.zeros((len(analogs), cfg["fp_bits"]), np.float32)
    sv = np.zeros(len(analogs), np.float64)
    aok = np.zeros(len(analogs), bool)
    for j, a in enumerate(analogs):
        mol = Chem.MolFromSmiles(a["smiles"])
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        A[j] = gen.GetFingerprintAsNumPy(mol)
        sv[j] = max(0.0, float(a["modcos"]) ** POW)
        aok[j] = True
    usable = [a for a, keep in zip(analogs, aok) if keep]
    A, sv = A[aok], sv[aok]
    tmax_all, amax_all, amean = np.zeros(n_rows), np.zeros(n_rows), np.zeros(n_rows)
    T = np.zeros((0, 0))
    if len(A):
        sumE = E.sum(1, dtype=np.float64)
        sumA = A.sum(1, dtype=np.float64)
        ix = np.where(ok)[0]
        inter = E[ix] @ A.T
        T = np.clip(inter.astype(np.float64) / (sumE[ix, None] + sumA[None, :] - inter + 1e-9), 0.0, 1.0)
        tmax_all[ix] = T.max(1)
        amax_all[ix] = (T * sv[None, :]).max(1)
        amean[ix] = (T @ sv) / (sv.sum() + 1e-9)

    # ---- fragment arm
    frag_mean = np.zeros(n_rows)
    frag_max = np.zeros(n_rows)
    frag_cov = np.zeros(n_rows)
    gate = np.zeros(n_rows)
    hybrid = np.zeros(n_rows)
    n_frag, n_match = 0, 0
    expl_frac = []
    if len(A):
        ix = np.where(ok)[0]
        sv_sum = sv.sum() + 1e-9
        conf = np.zeros(len(usable))
        frac = np.zeros((n_rows, len(usable)))
        for j, a in enumerate(usable):
            qs = qspec.get(str(a["adduct"]))
            items, c = explain(a, qs, sv[j])
            conf[j] = c
            if c > 0:
                expl_frac.append(c)
            n_frag += len(items)
            if not items:
                continue
            tot = float(sum(w for _, w in items))
            if tot <= 0:
                continue
            # candidates with zero fingerprint overlap cannot contain any piece of this anchor
            sel = ix[T[:, j] > 0.0]
            if not len(sel):
                continue
            for fmol, w in items:
                hit = np.array([mols[i].HasSubstructMatch(fmol) for i in sel], dtype=bool)
                n_match += int(hit.sum())
                frac[sel[hit], j] += w / tot
        frag_mean[ix] = (frac[ix] @ sv) / sv_sum
        if sv.size:
            frag_max[ix] = (frac[ix] * sv[None, :]).max(1) / max(float(sv.max()), 1e-9)
        wcov = sv * conf
        if float(wcov.sum()) > 0:
            frag_cov[ix] = (frac[ix] @ wcov) / (float(wcov.sum()) + 1e-9)
        if T.shape[1]:
            if float(wcov.sum()) > 0:
                gate[ix] = (T @ wcov) / (float(wcov.sum()) + 1e-9)
            hybrid[ix] = ((0.5 * T + 0.5 * frac[ix]) @ sv) / sv_sum

    arms = dict(amean=amean, amax=amax_all, tmax=tmax_all, frag_mean=frag_mean, frag_max=frag_max,
                frag_cov=frag_cov, gate=gate, hybrid=hybrid)
    out = dict(key=key, truth_row=truth_row, n_rows=n_rows, n_unique=n_unique, rank_pop=rank_pop,
               rank_model=rank_model, rank_blend=rank_blend, n_analog=int(len(A)),
               n_frag=int(n_frag), n_match=int(n_match),
               expl_frac=float(np.mean(expl_frac)) if expl_frac else 0.0,
               truth_tmax=float(tmax_all[tidx]), truth_amax=float(amax_all[tidx]),
               truth_frag=float(frag_mean[tidx]),
               secs=round(time.time() - t0, 2), t_model=round(t_model, 2))

    zm = ab._z(scores, finite)
    zb = ab._z(blend, np.isfinite(blend))
    for name, v in arms.items():
        rank, _ = ab._rank(v, truth_row, keys)
        out["rank_" + name] = rank
        z = ab._z(v, ok)
        for i, lam in enumerate(ab.MODEL_LAMS, 1):
            out[f"rank_m{i}_{name}"] = ab._rank(np.where(finite, zm + lam * z, -np.inf), truth_row, keys)[0]
        for i, lam in enumerate(ab.BLEND_LAMS, 1):
            out[f"rank_b{i}_{name}"] = ab._rank(np.where(np.isfinite(blend), zb + lam * z, -np.inf),
                                               truth_row, keys)[0]
    print("done", key, n_rows, n_frag, n_match, out["secs"], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="analog_deployed_neighbors.parquet")
    ap.add_argument("--anchors", default="an_frag_anchors_warm.parquet")
    ap.add_argument("--out", default="an_frag_warm.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pop = pd.read_parquet(WORK / "big_depth_population.parquet")
    sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
    sp = sp[["inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]].copy()
    sp["inchikey14"] = sp.inchikey14.astype(str)
    by = {}
    for r in sp.itertuples(index=False):
        by.setdefault(r.inchikey14, []).append(dict(
            mzs=r.ms2_mzs, intensities=r.ms2_normalized_intensities, precursor_mz=float(r.precursor_mz),
            adduct=r.adduct, ionization_mode=r.ionization_mode, collision_energy=r.collision_energy_ev))

    # deployed consensus query spectra (same function the deployed neighbours were scored with)
    ns = anf.nnet_ns()
    test = sp.rename(columns={"inchikey14": "molecule_id"}).copy()
    qspecs = ns["build_spectra"](test, set(pop.key.astype(str)))

    anch = pd.read_parquet(WORK / args.anchors)
    anch = anch.rename(columns={"mz": "mzs", "amp": "amps"})
    spec = {}
    for r in anch.itertuples(index=False):
        spec[(str(r.key), str(r.libkey))] = dict(adduct=str(r.adduct), lprec=float(r.lprec),
                                                 mzs=list(r.mzs), amps=list(r.amps))
    nb = pd.read_parquet(WORK / args.nb)
    ana = {}
    for r in nb.itertuples(index=False):
        s = spec.get((str(r.key), str(r.libkey)))
        if s is None:
            continue
        ana.setdefault(str(r.key), []).append(dict(smiles=str(r.smiles), modcos=float(r.modcos), **s))

    # validation: the reconstructed anchors must reproduce the stored modified cosine
    mc = ns["modified_cosine"]
    devs = []
    for r in nb.itertuples(index=False):
        s = spec.get((str(r.key), str(r.libkey)))
        qs = qspecs.get(str(r.key), {})
        if s is None or s["adduct"] not in qs:
            continue
        q = qs[s["adduct"]]
        cos, matches = mc((np.asarray(s["mzs"]), np.asarray(s["amps"]), s["lprec"]),
                          (np.asarray(q[0]), np.asarray(q[1]), float(q[2])))
        devs.append(abs(cos - float(r.modcos)))
    print("anchor spectrum check: n", len(devs), "median |modcos-recomputed|", round(float(np.median(devs)), 6),
          "p95", round(float(np.percentile(devs, 95)), 6), flush=True)

    tasks = [(str(r.key), str(r.key), float(r.mass), by[str(r.key)], ana.get(str(r.key), []),
              qspecs.get(str(r.key), {})) for r in pop.itertuples(index=False) if str(r.key) in by]
    if args.limit and args.limit < len(tasks):
        tasks = tasks[:args.limit]
    print("tasks", len(tasks), "with anchors", sum(1 for t in tasks if t[4]), "workers", args.workers,
          "anchors", len(anch), flush=True)

    t0 = time.time()
    with Pool(args.workers, initializer=ab._init) as P:
        res = P.map(job, tasks, chunksize=1)
    sec = time.time() - t0
    df = pd.DataFrame(res)
    print("wall", round(sec, 1), flush=True)
    if "error" in df:
        print(df[df.error.notna()][["key", "error"]].to_string())

    base, mrr5m = ab.metrics(df)
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in base.items()}, indent=2))
    print("5-slot merge mrr5 / headline gain")
    for c, v in sorted(mrr5m.items(), key=lambda kv: -kv[1])[:24]:
        print(f"  {c:24s} {v:.5f}  gain {0.4 * ab.Q * v:+.5f}")

    cis = {}
    for arm in ("amean", "amax", "frag_mean", "frag_max", "frag_cov", "gate", "hybrid"):
        for i in range(1, len(ab.MODEL_LAMS) + 1):
            col = f"rank_m{i}_{arm}"
            if col in df:
                cis[col + "_vs_model"] = ab.boot(df, col, "rank_model")
                if arm not in ("amean", "amax") and f"rank_m{i}_amean" in df:
                    cis[col + "_vs_amean"] = ab.boot(df, col, f"rank_m{i}_amean")
    print("\npaired bootstrap (5-slot mrr delta)")
    for k, v in sorted(cis.items(), key=lambda kv: -kv[1]["mean"])[:20]:
        print(f"  {k:34s} mean {v['mean']:+.5f} 90% [{v['lo90']:+.5f},{v['hi90']:+.5f}] "
              f"95% [{v['lo95']:+.5f},{v['hi95']:+.5f}] p<=0 {v['p_le0']:.3f}")

    out = dict(n_tasks=len(df), wall_secs=sec, workers=args.workers, nb=args.nb, anchors=args.anchors,
               pow=POW, metrics=base, mrr5_merge=mrr5m, boot=cis, rows=df.to_dict("records"))
    (WORK / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", WORK / args.out)


if __name__ == "__main__":
    main()
