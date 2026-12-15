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
FOLD = ROOT / "ext/dmitriigluzdov__casmi26-identity-disjoint-validation-folds/structures.parquet"
TE = rdMolStandardize.TautomerEnumerator()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_key(smi: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(mol)[:14] or None if mol is not None else None
    except Exception:
        return None


def official_key(smi: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(TE.Canonicalize(mol))[:14] or None
    except Exception:
        return None


def ex_reorder(cands: list[str], keys: list[str | None], tier_a: set[str], tier_b: set[str]) -> list[str]:
    a = [key is not None and key in tier_a for key in keys]
    b = [key is not None and key not in tier_a and key in tier_b for key in keys]
    if not any(a) and not any(b):
        return list(cands)
    idx = list(range(len(cands)))
    head = [] if a[0] else [0]
    rest = idx[1:] if head else idx
    order = head + [i for i in rest if not a[i] and not b[i]] + [i for i in rest if b[i]] + [i for i in rest if a[i]]
    return [cands[i] for i in order]


def read_sub(path: Path) -> dict[str, list[str]]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(mid): joined.split(";") for mid, joined in zip(frame.molecule_id, frame.smiles)}


def main() -> None:
    train = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    e180_raw = set(train.loc[train.ingest_lib == "enveda-180", "inchikey14"].dropna().astype(str))
    other_raw = set(train.loc[~train.ingest_lib.isin(["enveda-180", "enveda-np-examples"]), "inchikey14"].dropna().astype(str))

    structures = pd.read_parquet(FOLD, columns=["inchikey14", "scorer_key", "smiles"])
    structures["inchikey14"] = structures.inchikey14.astype(str)
    structures["scorer_key"] = structures.scorer_key.astype(str)
    key_to_scorer = dict(zip(structures.inchikey14, structures.scorer_key))
    missing_scorer = [key for key in e180_raw | other_raw if key_to_scorer.get(key, "") == ""]
    e180_canonical = {key_to_scorer[key] for key in e180_raw if key_to_scorer.get(key)}
    other_canonical = {key_to_scorer[key] for key in other_raw if key_to_scorer.get(key)}

    pool = pq.read_table(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet", columns=["key", "src"]).to_pandas()
    pool_nat = set(pool.loc[pool.src >= 2, "key"].dropna().astype(str))
    npath = OUT / "natural_product_knowledge_table/natural_products.parquet"
    natdf = pd.read_parquet(npath, columns=["ik14", "scorer_key"])
    natural_raw = pool_nat | set(natdf.ik14.dropna().astype(str)) | set(natdf.scorer_key.dropna().astype(str))
    natural_canonical = pool_nat | set(natdf.scorer_key.dropna().astype(str))

    tier_a_raw = e180_raw - natural_raw
    tier_b_raw = (other_raw - e180_raw) - natural_raw
    tier_a_canonical = e180_canonical - natural_canonical
    tier_b_canonical = (other_canonical - e180_canonical) - natural_canonical

    pre = read_sub(OUT / "submission_pre_e180x.csv")
    raw_out, canonical_out = {}, {}
    decisions = []
    for mid, cands in pre.items():
        rkeys = [raw_key(smi) for smi in cands]
        okeys = [official_key(smi) for smi in cands]
        raw_flags = [(key in tier_a_raw, key in tier_b_raw) for key in rkeys]
        canonical_flags = [(key in tier_a_canonical, key in tier_b_canonical) for key in okeys]
        raw_out[mid] = ex_reorder(cands, rkeys, tier_a_raw, tier_b_raw)
        canonical_out[mid] = ex_reorder(cands, okeys, tier_a_canonical, tier_b_canonical)
        for rank, (smi, rk, ok, rf, cf) in enumerate(zip(cands, rkeys, okeys, raw_flags, canonical_flags), 1):
            if rf != cf:
                decisions.append({
                    "molecule_id": mid,
                    "rank": rank,
                    "smiles": smi,
                    "raw14": rk,
                    "official14": ok,
                    "raw_tier_a": rf[0],
                    "raw_tier_b": rf[1],
                    "canonical_tier_a": cf[0],
                    "canonical_tier_b": cf[1],
                })

    report = {
        "fold_structures": str(FOLD),
        "fold_structures_sha256": sha256(FOLD),
        "counts": {
            "e180_raw": len(e180_raw),
            "e180_canonical": len(e180_canonical),
            "other_raw": len(other_raw),
            "other_canonical": len(other_canonical),
            "natural_raw": len(natural_raw),
            "natural_canonical": len(natural_canonical),
            "tier_a_raw": len(tier_a_raw),
            "tier_a_canonical": len(tier_a_canonical),
            "tier_b_raw": len(tier_b_raw),
            "tier_b_canonical": len(tier_b_canonical),
            "train_keys_missing_scorer": len(missing_scorer),
        },
        "pre_e180x": {
            "sha256": sha256(OUT / "submission_pre_e180x.csv"),
            "raw_changed_lists": sum(raw_out[mid] != pre[mid] for mid in pre),
            "raw_top1_changed": sum(raw_out[mid][0] != pre[mid][0] for mid in pre),
            "canonical_changed_lists": sum(canonical_out[mid] != pre[mid] for mid in pre),
            "canonical_top1_changed": sum(canonical_out[mid][0] != pre[mid][0] for mid in pre),
            "canonical_vs_raw_changed_lists": sum(canonical_out[mid] != raw_out[mid] for mid in pre),
            "canonical_vs_raw_top1_changed": sum(canonical_out[mid][0] != raw_out[mid][0] for mid in pre),
            "tier_decision_changed_rows": len(decisions),
            "tier_decision_changed_lists": len({row["molecule_id"] for row in decisions}),
        },
        "tier_decision_changes": decisions,
    }
    (OUT / "ideas4_b_e180x_canonical_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
