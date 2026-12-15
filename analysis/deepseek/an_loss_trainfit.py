"""AN_LOSS train fit: neutral-loss detection floor per loss, fitted on timsTOF train.

For every timsTOF train molecule (bench holdout keys excluded):
  has[L]   = structure matches the loss's SMARTS
  mrl[L]   = max relative intensity of a peak at precursor_eff - mass(L) within 10 ppm
             over all its spectra (precursor_eff = precursor - adduct shift)

Saves work/an_loss_trainmols.parquet (one row per molecule), then sweeps floors and
writes work/an_loss_trainfit.json with per-loss precision/recall curves and the
chosen floor (max recall s.t. precision >= 0.90, >= 30 fires).

Run: py -3.14 -X utf8 analysis/deepseek/an_loss_trainfit.py
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"
PPM = 10.0

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

# ---- the task's loss table (exact monoisotopic masses) + SMARTS mapping ----
PATT = {
    "sugar6":   "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4][CX4][CX4][CX4]1",
    "sugar5":   "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4][CX4][CX4]1",
    "glucA":    "[#6,#7,#8,#16]-[CX4;H1]1[OX2][CX4]([CX3](=O)[OX2H1])[CX4][CX4][CX4]1",
    "malonyl":  "[#6][OX2][CX3](=O)[CX4;H2][CX3](=O)[OX2H1,OX2]",
    "cooh":     "[CX3](=O)[OX2H1]",
    "ome":      "[OX2][CH3]",
    "ch3het":   "[CH3]~[#7,#8,#16]",
    "ch3aryl":  "[c][CH3]",
    "nh2":      "[NX3;H2]",
    "oh":       "[OX2H1]",
}
LOSSES = [  # (name, monoisotopic mass, SMARTS keys)
    ("hexose162", 162.052824, ["sugar6"]),
    ("deoxy146",  146.057909, ["sugar6"]),
    ("pentose132", 132.042259, ["sugar5"]),
    ("glucA176",  176.032088, ["glucA"]),
    ("malonyl86",  86.000394, ["malonyl"]),
    ("co2_44",     43.989829, ["cooh"]),
    ("meo31task",  31.989829, ["ome"]),   # the task sheet's 31.9898 (=O2, see report)
    ("meo31",      31.018390, ["ome"]),   # true CH3O radical, diagnostic
    ("me15",       15.023475, ["ch3het", "ch3aryl"]),
    ("h2o18",      18.010565, ["oh"]),
    ("nh3_17",     17.026549, ["nh2"]),
]
LNAMES = [n for n, _, _ in LOSSES]
LMASS = np.array([m for _, m, _ in LOSSES], np.float64)
LTOL = LMASS * PPM * 1e-6


def adduct_shift(adduct, neutral):
    """Shift subtracted from precursor to get the ion the losses fragment from."""
    a = str(adduct)
    if a in ("[M+H]+", "[M-H]-", "[M+Na]+", "[M+Cl]-"):
        return 0.0
    if a in ("[2M+H]+", "[2M-H]-", "[2M+Na]+"):
        return -float(neutral)
    if a == "[M+NH4]+":
        return 17.026549
    if a == "[M+CH2O2-H]-":
        return 46.005481
    return None  # unknown adduct -> spectrum unusable for loss detection


def main():
    t0 = time.time()
    bench = set(pd.read_parquet(WORK / "big_depth_population.parquet").key.astype(str))
    patt = {k: Chem.MolFromSmarts(v) for k, v in PATT.items()}
    assert all(v is not None for v in patt.values())

    cols = ["inchikey14", "normalized_smiles", "instrument_type", "adduct",
            "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    pf = pq.ParquetFile(ROOT / "data/train.parquet")
    print("row groups", pf.num_row_groups, flush=True)

    mrl = {}      # ik -> float32[L] max relative loss intensity
    nspec = {}    # ik -> usable spectra count
    skipped = {"bad_adduct": 0, "bad_smiles": 0, "rows": 0, "tims_rows": 0}
    smiles_cache = {}

    def process(g):
        ik = str(g.name)
        smi = g.normalized_smiles.iloc[0]
        if ik not in smiles_cache:
            smiles_cache[ik] = smi
        if ik not in mrl:
            mrl[ik] = np.zeros(len(LOSSES), np.float32)
            nspec[ik] = 0
        # neutral mass once (dimer shifts need it)
        mol = Chem.MolFromSmiles(str(smi)) if smi is not None else None
        if mol is None:
            skipped["bad_smiles"] += 1
            return
        neutral = Descriptors.ExactMolWt(mol)
        for i in range(len(g)):
            sh = adduct_shift(g.adduct.iloc[i], neutral)
            if sh is None:
                skipped["bad_adduct"] += 1
                continue
            eff = float(g.precursor_mz.iloc[i]) - sh
            mz = np.asarray(g.ms2_mzs.iloc[i], np.float64)
            it = np.asarray(g.ms2_normalized_intensities.iloc[i], np.float64)
            mx = it.max()
            if mx <= 0 or not len(mz):
                continue
            rel = it / mx
            nspec[ik] += 1
            losses = eff - mz
            match = np.abs(losses[:, None] - LMASS[None, :]) <= LTOL[None, :]
            hitcol = match.any(0)
            if not hitcol.any():
                continue
            for j in np.where(hitcol)[0]:
                v = rel[match[:, j]].max()
                if v > mrl[ik][j]:
                    mrl[ik][j] = v

    batches = 0
    for batch in pf.iter_batches(batch_size=100_000, columns=cols):
        df = batch.to_pandas()
        skipped["rows"] += len(df)
        df = df[df.instrument_type.astype(str).str.contains("tims", case=False)]
        df = df[~df.inchikey14.astype(str).isin(bench)]
        if not len(df):
            continue
        skipped["tims_rows"] += len(df)
        df.groupby("inchikey14", sort=False).apply(process, include_groups=False)
        batches += 1
        print("batch", batches, "mols", len(mrl), "t", round(time.time() - t0, 1), flush=True)

    print("molecules", len(mrl), "skipped", skipped, flush=True)

    # has[] from cached SMILES
    rows = []
    for ik, smi in smiles_cache.items():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        has = {k: bool(mol.HasSubstructMatch(p)) for k, p in patt.items()}
        rows.append(dict(ik=ik, nspec=nspec.get(ik, 0),
                         **{f"has_{n}": int(any(has[k] for k in sm_keys))
                            for n, _, sm_keys in LOSSES},
                         **{f"mrl_{n}": float(mrl[ik][j]) for j, (n, _, _) in enumerate(LOSSES)}))
    out = pd.DataFrame(rows)
    out.to_parquet(WORK / "an_loss_trainmols.parquet", index=False)
    print("saved trainmols", out.shape, round(time.time() - t0, 1), flush=True)

    # ---- floor sweep ----
    floors = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]
    curve = {}
    chosen = {}
    for j, (n, mass, sm_keys) in enumerate(LOSSES):
        has = out[f"has_{n}"].values.astype(bool)
        m = out[f"mrl_{n}"].values
        n_has = int(has.sum())
        rows_c = []
        for f in floors:
            fired = m > f
            nf = int(fired.sum())
            tp = int((fired & has).sum())
            prec = tp / nf if nf else None
            rec = tp / n_has if n_has else None
            rows_c.append(dict(floor=f, fired=nf, tp=tp, precision=prec, recall=rec,
                               fire_rate=nf / len(out)))
        # pick: max recall s.t. precision >= 0.90 and fired >= 30
        ok = [r for r in rows_c if r["precision"] is not None and r["precision"] >= 0.90
              and r["fired"] >= 30 and r["recall"] is not None and r["recall"] > 0]
        pick = max(ok, key=lambda r: r["recall"]) if ok else None
        # stricter 0.95 variant
        ok95 = [r for r in rows_c if r["precision"] is not None and r["precision"] >= 0.95
                and r["fired"] >= 30 and r["recall"] is not None and r["recall"] > 0]
        pick95 = max(ok95, key=lambda r: r["recall"]) if ok95 else None
        curve[n] = dict(n_mols=len(out), n_has=n_has, has_rate=n_has / len(out),
                        rows=rows_c, pick=pick, pick95=pick95)
        chosen[n] = pick
        print(f"{n:12s} has {n_has:6d} ({n_has/len(out):.3f})  pick "
              f"{pick['floor'] if pick else None}  "
              f"prec {pick['precision'] if pick else None}  rec {pick['recall'] if pick else None}",
              flush=True)

    (WORK / "an_loss_trainfit.json").write_text(
        json.dumps(dict(curve=curve, floors=floors,
                        n_mols=int(len(out)), skipped=skipped), indent=2), encoding="utf-8")
    print("saved fit json", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
