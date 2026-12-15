from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "deepseek" / "p524_kaggle_out"
NP_DIR = OUT / "natural_product_knowledge_table"
TE = rdMolStandardize.TautomerEnumerator()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def raw_key(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:
        return None


def official_key(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        return Chem.MolToInchiKey(TE.Canonicalize(m))[:14] or None
    except Exception:
        return None


def ex_reorder(cands: list[str], keys: list[str | None], tier_a: set[str], tier_b: set[str], use_b: bool = True) -> list[str]:
    a = [k is not None and k in tier_a for k in keys]
    b = [use_b and k is not None and k not in tier_a and k in tier_b for k in keys]
    if not any(a) and not any(b):
        return list(cands)
    idx = list(range(len(cands)))
    head = [] if a[0] else [0]
    rest = idx[1:] if head else idx
    order = head + [i for i in rest if not a[i] and not b[i]] + [i for i in rest if b[i]] + [i for i in rest if a[i]]
    return [cands[i] for i in order]


def main() -> None:
    train_path = ROOT / "data" / "train.parquet"
    pool_path = ROOT / "ext" / "ahmedberatozer__casmi26-v2-pool" / "pool_meta.parquet"
    np_path = NP_DIR / "natural_products.parquet"
    sub_path = OUT / "baseline_submission.csv"
    audit_path = OUT / "e180x_audit.json"

    tbl = pq.read_table(train_path, columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    e180 = set(tbl.loc[tbl.ingest_lib == "enveda-180", "inchikey14"].dropna().astype(str))
    other = set(tbl.loc[~tbl.ingest_lib.isin(["enveda-180", "enveda-np-examples"]), "inchikey14"].dropna().astype(str))

    pm = pq.read_table(pool_path, columns=["key", "src"]).to_pandas()
    nat = set(pm.loc[pm.src >= 2, "key"].dropna().astype(str))
    cols = pq.read_schema(np_path).names
    ndf = pq.read_table(np_path, columns=[c for c in ("ik14", "scorer_key") if c in cols]).to_pandas()
    for col in ndf.columns:
        nat |= set(ndf[col].dropna().astype(str))

    tier_a = e180 - nat
    tier_b = (other - e180) - nat
    reference = json.loads(audit_path.read_text(encoding="utf-8"))
    set_counts = {
        "e180": len(e180),
        "other": len(other),
        "natural": len(nat),
        "tier_a": len(tier_a),
        "tier_b": len(tier_b),
    }
    for key, value in set_counts.items():
        print(f"SET {key} {value} expected {reference.get(key)}")

    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    rows: list[dict] = []
    changed = 0
    top1_changed = 0
    for mid, joined in zip(sub.molecule_id.astype(str), sub.smiles.astype(str)):
        cands = joined.split(";")
        rkeys = [raw_key(s) for s in cands]
        okeys = [official_key(s) for s in cands]
        fa = [k is not None and k in tier_a for k in rkeys]
        fb = [k is not None and k not in tier_a and k in tier_b for k in rkeys]
        out = ex_reorder(cands, rkeys, tier_a, tier_b, True)
        changed += out != cands
        top1_changed += bool(out and cands and out[0] != cands[0])
        for rank, (smi, rk, ok, a, b) in enumerate(zip(cands, rkeys, okeys, fa, fb), 1):
            rows.append({
                "molecule_id": mid,
                "rank": rank,
                "smiles": smi,
                "raw14": rk,
                "official14": ok,
                "raw_official_mismatch": rk != ok,
                "raw_in_e180": rk in e180,
                "raw_in_other": rk in other,
                "raw_in_natural": rk in nat,
                "tier_a": a,
                "tier_b": b,
            })

    df = pd.DataFrame(rows)
    real = df[df.molecule_id.map(sub.smiles.str.split(";").str.len()) > 1] if False else df
    mismatch = df[df.raw_official_mismatch]
    print("SUBMISSION", sub_path, "sha256", sha256(sub_path), "rows", len(sub), "candidate_rows", len(df))
    print("ROW_LENGTHS", sub.smiles.str.split(";").str.len().value_counts().sort_index().to_dict())
    print("RECONSTRUCTED", {"changed_lists": changed, "top1_changed": top1_changed})
    print("MISMATCH_ROWS", len(mismatch), "lists", mismatch.molecule_id.nunique())
    if len(mismatch):
        print(mismatch[["molecule_id", "rank", "smiles", "raw14", "official14", "raw_in_e180", "raw_in_other", "raw_in_natural", "tier_a", "tier_b"]].to_string(index=False))
    lead = df[df.groupby("molecule_id")["rank"].transform("min") == df["rank"]]
    print("LEAD_A", int(lead.tier_a.sum()), "LEAD_B", int(lead.tier_b.sum()), "LEAD_MISMATCH", int(lead.raw_official_mismatch.sum()))
    print("FLAGGED_A", int(df.tier_a.sum()), "FLAGGED_B_RANKS2_25", int(df[df["rank"] > 1].tier_b.sum()))

    report = {
        "set_counts": set_counts,
        "reference_set_counts": {k: reference.get(k) for k in set_counts},
        "baseline_submission": str(sub_path),
        "baseline_sha256": sha256(sub_path),
        "submission_rows": len(sub),
        "candidate_rows": len(df),
        "row_lengths": {str(k): int(v) for k, v in sub.smiles.str.split(";").str.len().value_counts().sort_index().items()},
        "reconstructed_changed_lists": int(changed),
        "reconstructed_top1_changed": int(top1_changed),
        "raw_official_mismatch_rows": int(len(mismatch)),
        "raw_official_mismatch_lists": int(mismatch.molecule_id.nunique()),
        "lead_tier_a": int(lead.tier_a.sum()),
        "lead_tier_b": int(lead.tier_b.sum()),
        "lead_mismatch": int(lead.raw_official_mismatch.sum()),
        "flagged_a": int(df.tier_a.sum()),
        "flagged_b_ranks2_25": int(df[df["rank"] > 1].tier_b.sum()),
    }
    (OUT / "ideas4_b_e180x_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    df.to_parquet(OUT / "ideas4_b_e180x_candidates.parquet", index=False)


if __name__ == "__main__":
    main()
