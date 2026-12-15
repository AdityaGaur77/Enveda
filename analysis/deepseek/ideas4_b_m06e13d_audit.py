from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "deepseek" / "p524_kaggle_out"
TE = rdMolStandardize.TautomerEnumerator()
MID = "m_06e13d"


def key(smi: str, official: bool = False) -> str | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    if official:
        Chem.RemoveStereochemistry(m)
        m = TE.Canonicalize(m)
    return Chem.MolToInchiKey(m)[:14] or None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def list_for(path: Path, mid: str = MID) -> list[str]:
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    row = d[d.molecule_id == mid]
    return row.iloc[0].smiles.split(";")


def main() -> None:
    train = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    e180 = set(train.loc[train.ingest_lib == "enveda-180", "inchikey14"].dropna().astype(str))
    other = set(train.loc[~train.ingest_lib.isin(["enveda-180", "enveda-np-examples"]), "inchikey14"].dropna().astype(str))
    pm = pq.read_table(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet", columns=["key", "src"]).to_pandas()
    nat = set(pm.loc[pm.src >= 2, "key"].dropna().astype(str))
    npath = OUT / "natural_product_knowledge_table/natural_products.parquet"
    ndf = pq.read_table(npath, columns=[c for c in ("ik14", "scorer_key") if c in pq.read_schema(npath).names]).to_pandas()
    for c in ndf.columns:
        nat |= set(ndf[c].dropna().astype(str))
    tier_a = e180 - nat
    tier_b = (other - e180) - nat

    snaps = {}
    for name in ("submission_pre_e180x.csv", "submission.csv", "submission_before_vt.csv", "submission_e004_control.csv"):
        p = OUT / name
        if p.is_file():
            snaps[name] = list_for(p)
    rows = []
    for snap, cands in snaps.items():
        for rank, smi in enumerate(cands, 1):
            rk, ok = key(smi), key(smi, True)
            rows.append({
                "snapshot": snap, "rank": rank, "smiles": smi, "raw14": rk, "official14": ok,
                "mismatch": rk != ok,
                "raw_e180": rk in e180, "raw_other": rk in other, "raw_nat": rk in nat,
                "official_e180_rawset": ok in e180, "official_other_rawset": ok in other,
                "official_nat": ok in nat,
                "raw_tier_a": rk in tier_a, "raw_tier_b": rk in tier_b,
            })
    df = pd.DataFrame(rows)
    focus = df[df.snapshot == "submission.csv"]
    print("FINAL m_06e13d ALL CANDIDATES")
    print(focus[["snapshot", "rank", "smiles", "raw14", "official14", "mismatch", "raw_e180", "raw_nat", "official_e180_rawset", "official_other_rawset", "official_nat", "raw_tier_a", "raw_tier_b"]].to_string(index=False))

    # Exact visible truth: the test spectrum is an enveda-180 train-row duplicate.
    test = pd.read_parquet(ROOT / "data/test.parquet")
    tq = test[test.molecule_id == MID].copy()
    print("\nTEST ROWS", len(tq))
    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    train_all = pq.read_table(ROOT / "data/train.parquet", columns=cols).to_pandas()
    matches = []
    for _, tr in tq.iterrows():
        hit = train_all[
            (train_all.ingest_lib == "enveda-180")
            & (train_all.adduct.astype(str) == str(tr.adduct))
            & (train_all.ionization_mode.astype(str) == str(tr.ionization_mode))
            & (train_all.instrument_type.astype(str) == str(tr.instrument_type))
            & (np.abs(pd.to_numeric(train_all.precursor_mz, errors="coerce") - float(tr.precursor_mz)) < 0.02)
        ]
        for j, cr in hit.iterrows():
            tmz = np.asarray(tr.ms2_mzs, dtype=float)
            cmz = np.asarray(cr.ms2_mzs, dtype=float)
            ti = np.asarray(tr.ms2_normalized_intensities, dtype=float)
            ci = np.asarray(cr.ms2_normalized_intensities, dtype=float)
            same_mz = tmz.shape == cmz.shape and (np.array_equal(tmz, cmz) or (len(tmz) and np.allclose(tmz, cmz, rtol=0, atol=1e-10)))
            same_i = ti.shape == ci.shape and (np.array_equal(ti, ci) or (len(ti) and np.allclose(ti, ci, rtol=0, atol=1e-10)))
            if same_mz and same_i:
                matches.append({
                    "spectrum_id": str(tr.spectrum_id), "train_row": int(j),
                    "train_key": str(cr.inchikey14), "train_smiles": str(cr.normalized_smiles),
                    "train_formula": str(cr.molecular_formula), "precursor_mz": float(cr.precursor_mz),
                    "raw_e180": str(cr.inchikey14) in e180, "raw_nat": str(cr.inchikey14) in nat,
                    "official14": key(str(cr.normalized_smiles), True),
                    "raw14_recomputed": key(str(cr.normalized_smiles)),
                })
    md = pd.DataFrame(matches)
    print("\nEXACT SPECTRUM MATCHES", len(md))
    if len(md):
        print(md.to_string(index=False))

    # Rank the exact-match truth identities in each snapshot.
    truth_keys = set(md.train_key) if len(md) else set()
    truth_official = set(md.official14) if len(md) else set()
    truth_ranks = []
    for snap, cands in snaps.items():
        for rank, smi in enumerate(cands, 1):
            rk, ok = key(smi), key(smi, True)
            if rk in truth_keys or ok in truth_official:
                truth_ranks.append({"snapshot": snap, "rank": rank, "smiles": smi, "raw14": rk, "official14": ok})
    print("\nTRUTH RANKS")
    print(pd.DataFrame(truth_ranks).to_string(index=False) if truth_ranks else "NONE")

    report = {
        "mid": MID,
        "test_rows": len(tq),
        "exact_spectrum_matches": md.to_dict("records"),
        "truth_ranks": truth_ranks,
        "snapshot_hashes": {name: sha256(OUT / name) for name in snaps},
        "sets": {"e180": len(e180), "other": len(other), "nat": len(nat), "tier_a": len(tier_a), "tier_b": len(tier_b)},
    }
    (OUT / "ideas4_b_m06e13d_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
