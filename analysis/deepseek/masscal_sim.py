"""Independent MASSCAL confirmation on the real v66 pipeline's saved fused scores.

Pre-registered before reading results: 4*w0 is the only candidate arm. It must beat the shipped
piecewise mass penalty on MSG_NOT_TRAIN with paired-bootstrap 95% CI lower > 0, have a positive
point estimate on the stricter sanpier-validation subset, and corrected Gaussian must not lose to
raw Gaussian. w0 and raw-4*w0 are controls, not new candidates. No new weights are swept here.

The score is the pipeline's own fused_score (not a popularity proxy). SIM_DETRAIN removes the hidden
structure's train flag. MSG_NOT_TRAIN removes every truth in MassSpecGym's train fold; STRICT also
requires sanpier validation membership. No NIST data are used.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from r1prec_common import neutral_masses, query_spectra, validation_keys

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/masscal"
NBOOT = 10000
RDLogger.DisableLog("rdApp.*")


def corrected(raw_ppm, centre_ppm):
    raw = np.asarray(raw_ppm, dtype=np.float64)
    return ((1.0 + raw * 1e-6) / (1.0 + float(centre_ppm) * 1e-6) - 1.0) * 1e6


def rr25(truth, order):
    if truth not in order:
        return 0.0
    p = int(np.where(order == truth)[0][0])
    return 1.0 / (p + 1) if p < 25 else 0.0


def exact_mw(smi, cache):
    if smi not in cache:
        try:
            m = Chem.MolFromSmiles(smi)
            cache[smi] = float(Descriptors.ExactMolWt(m)) if m is not None else np.nan
        except Exception:
            cache[smi] = np.nan
    return cache[smi]


def main():
    bench_cal = json.loads((OUT / "bench_summary.json").read_text(encoding="utf-8"))["protocol"]
    centre = float(bench_cal["centre_ppm"])
    sigma = float(bench_cal["sigma_corrected_ppm"])
    sigma_raw = float(bench_cal["sigma_raw_ppm"])
    w0 = float(bench_cal["gaussian_w0"])
    w0_raw = float(bench_cal["gaussian_raw_w0"])

    validation = validation_keys()
    query = query_spectra(validation, families=("out_v66",))
    neutral = neutral_masses(query)
    msg = pd.read_csv(ROOT / "ext/massspecgym/MassSpecGym.tsv", sep="\t",
                      usecols=["inchikey", "fold"], low_memory=False)
    msg["k14"] = msg.inchikey.astype(str).str[:14]
    msg_train = set(msg.loc[msg.fold == "train", "k14"])

    truths = {}
    for f in sorted(glob.glob(str(ROOT / "work/out_v66-sim*/sim_truth.csv"))):
        t = pd.read_csv(f)
        for r in t.itertuples(index=False):
            truths[str(r.mid)] = dict(ik=str(r.ik), key=str(r.key), src=str(r.src))
    frames = []
    for f in sorted(glob.glob(str(ROOT / "work/out_v66-sim*/rank_rows.parquet"))):
        frames.append(pd.read_parquet(f))
    D = pd.concat(frames, ignore_index=True)
    mass_cache = {}
    mols = []
    for mid, g in D.groupby("mid", sort=True):
        y = g.is_truth.to_numpy().astype(bool)
        meta = truths.get(str(mid))
        if y.sum() != 1 or meta is None or meta["ik"] not in neutral:
            continue
        nm = float(neutral[meta["ik"]])
        raw = np.asarray([(exact_mw(str(s), mass_cache) - nm) / nm * 1e6 for s in g.smiles], dtype=np.float64)
        # Missing masses receive zero mass adjustment, preserving the base exactly for that candidate.
        raw = np.where(np.isfinite(raw), raw, 0.0)
        corr = corrected(raw, centre)
        base = g.fused_score.to_numpy(dtype=np.float64)
        d = np.abs(raw - (-1.5))
        piece = -0.15 * np.minimum(1.0, np.maximum(0.0, (d - 3.0) / 5.0))
        ll = -0.5 * (corr / sigma) ** 2
        ll_raw = -0.5 * (raw / sigma_raw) ** 2
        scores = dict(base=base, shipped=base + piece,
                      gaussian_w0=base + w0 * ll,
                      gaussian_4w0=base + 4.0 * w0 * ll,
                      gaussian_raw_4w0=base + 4.0 * w0_raw * ll_raw)
        mols.append(dict(mid=str(mid), key=meta["key"], src=meta["src"],
                         not_msg_train=meta["key"] not in msg_train,
                         sanpier_validation=meta["key"] in validation,
                         truth=int(np.argmax(y)),
                         orders={k: np.argsort(-v, kind="stable") for k, v in scores.items()}))
    print(f"usable molecules {len(mols)}; neutral queries {len(neutral)}; centre {centre:+.6f}; "
          f"4w0 {4*w0:.8g}", flush=True)

    populations = dict(
        MSG_NOT_TRAIN=[m for m in mols if m["not_msg_train"]],
        STRICT=[m for m in mols if m["not_msg_train"] and m["sanpier_validation"]],
        E180_NOT_TRAIN=[m for m in mols if m["not_msg_train"] and m["src"] == "e180"],
        E180_STRICT=[m for m in mols if m["not_msg_train"] and m["sanpier_validation"] and m["src"] == "e180"],
    )
    rng = np.random.default_rng(20261203)
    result = dict(protocol=dict(
        candidate="4*w0 only; fixed before this run", centre_ppm=centre, sigma_ppm=sigma, w0=w0,
        score="v66 rank_rows.fused_score + mass adjustment",
        MSG_NOT_TRAIN="truth InChIKey14 absent from MassSpecGym train fold",
        STRICT="MSG_NOT_TRAIN and truth key in sanpier validation",
        bootstrap="10,000 paired molecule draws, seed 20261203", nist=False), populations={})
    for pname, rows in populations.items():
        if not rows:
            continue
        n = len(rows)
        draws = rng.integers(0, n, size=(NBOOT, n))
        vals = {}
        for arm in ("base", "shipped", "gaussian_w0", "gaussian_4w0", "gaussian_raw_4w0"):
            vals[arm] = np.asarray([rr25(m["truth"], m["orders"][arm]) for m in rows])
        out = {}
        print(f"\n{pname}: n={n}", flush=True)
        for arm, ref in (("base", "base"), ("shipped", "base"), ("gaussian_w0", "shipped"),
                         ("gaussian_4w0", "shipped"), ("gaussian_raw_4w0", "shipped"),
                         ("gaussian_4w0", "gaussian_raw_4w0")):
            label = arm if arm != "gaussian_4w0" or ref != "gaussian_raw_4w0" else "corrected_minus_raw_4w0"
            rr = vals[arm]
            delta = rr - vals[ref]
            bd = delta[draws].mean(axis=1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            fix = brk = 0
            for m in rows:
                a, b = m["orders"][arm], m["orders"][ref]
                fix += int(a[0] == m["truth"] and b[0] != m["truth"])
                brk += int(a[0] != m["truth"] and b[0] == m["truth"])
            rec = dict(arm=arm, reference=ref, n=n, mrr=float(rr.mean()), dmrr=float(delta.mean()),
                       ci95=[float(lo), float(hi)], rank1_fixed=int(fix), rank1_broken=int(brk),
                       improved=int((rr > vals[ref]).sum()), worsened=int((rr < vals[ref]).sum()))
            out[label] = rec
            print(f"  {label:28s} vs {ref:18s} MRR {rr.mean():.6f} d {delta.mean():+.6f} "
                  f"[{lo:+.6f},{hi:+.6f}] +{fix}/-{brk} imp/worse {rec['improved']}/{rec['worsened']}", flush=True)
        result["populations"][pname] = out
    (OUT / "sim_summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/'sim_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
