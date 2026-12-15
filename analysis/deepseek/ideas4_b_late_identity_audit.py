from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "deepseek" / "p524_kaggle_out"
TE = rdMolStandardize.TautomerEnumerator()


def read_sub(name: str) -> dict[str, list[str]]:
    frame = pd.read_csv(OUT / name, dtype=str, keep_default_na=False)
    return {str(mid): joined.split(";") for mid, joined in zip(frame.molecule_id, frame.smiles)}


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


def ranks(cands: list[str]) -> dict[str, int]:
    return {smi: rank for rank, smi in enumerate(cands, 1)}


def main() -> None:
    pre_npx = read_sub("submission_pre_npx.csv")
    post_npx = read_sub("submission_pre_npf.csv")
    post_npf = read_sub("submission_pre_e180x.csv")
    before_vt = read_sub("submission_before_vt.csv")
    final = read_sub("submission.csv")

    train = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
    examples = set(train.loc[train.ingest_lib == "enveda-np-examples", "inchikey14"].dropna().astype(str))
    pool = pq.read_table(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet", columns=["key", "src"]).to_pandas()
    pool_nat = set(pool.loc[pool.src >= 2, "key"].dropna().astype(str))
    table = pd.read_parquet(OUT / "natural_product_knowledge_table/natural_products.parquet", columns=["ik14", "scorer_key", "np_pathway"])
    ik14 = set(table.ik14.dropna().astype(str))
    scorer = set(table.scorer_key.dropna().astype(str))
    npx_raw_table = ik14 | examples | pool_nat
    npx_official_table = scorer | examples | pool_nat

    report: dict = {"stages": {}, "npx_rank1_gate_candidates": [], "npf_family_checks": []}

    for label, before, after in [
        ("npx", pre_npx, post_npx),
        ("npf", post_npx, post_npf),
    ]:
        changed = [mid for mid in before if before[mid] != after[mid]]
        report["stages"][label] = {
            "changed_lists": len(changed),
            "top1_changed": sum(before[mid][0] != after[mid][0] for mid in before),
            "changed_ids": changed,
        }

    # NPX's table join can affect only the leader and alternatives at ranks 2-5.
    for mid, cands in pre_npx.items():
        for rank, smi in enumerate(cands[:5], 1):
            rk, ok = raw_key(smi), official_key(smi)
            raw_in = rk in npx_raw_table
            official_in = ok in npx_official_table
            if raw_in != official_in:
                report["npx_rank1_gate_candidates"].append({
                    "molecule_id": mid,
                    "rank": rank,
                    "smiles": smi,
                    "raw14": rk,
                    "official14": ok,
                    "raw_in_table": raw_in,
                    "official_in_table": official_in,
                    "leader": rank == 1,
                    "npx_after_rank": ranks(post_npx[mid]).get(smi),
                })

    # NPF's family lookup must be consistent with the scorer's standardized key.
    def family(value) -> str | None:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "unknown", "[]"}:
            return None
        return text.replace("[", "").replace("]", "").replace("'", "").split("|")[0].split(";")[0].split(",")[0].strip() or None

    table["family"] = table.np_pathway.map(family)
    fam_by_ik = dict(zip(table.ik14.astype(str), table.family))
    fam_by_scorer = dict(zip(table.scorer_key.astype(str), table.family))
    for mid, cands in pre_npx.items():
        for rank, smi in enumerate(cands, 1):
            rk, ok = raw_key(smi), official_key(smi)
            if rk == ok:
                continue
            raw_family = fam_by_ik.get(rk)
            official_family = fam_by_scorer.get(ok)
            report["npf_family_checks"].append({
                "molecule_id": mid,
                "rank": rank,
                "smiles": smi,
                "raw14": rk,
                "official14": ok,
                "raw_family_by_ik14": raw_family,
                "official_family_by_scorer_key": official_family,
                "family_equal": raw_family == official_family,
                "npf_after_rank": ranks(post_npf[mid]).get(smi),
                "npf_changed_list": pre_npx[mid] != post_npf[mid],
            })

    report["npx_rank1_gate_candidates"] = [
        row for row in report["npx_rank1_gate_candidates"] if row["rank"] == 1 or row["rank"] <= 5
    ]
    report["npx_membership_changed_rows"] = len(report["npx_rank1_gate_candidates"])
    report["npx_membership_changed_leaders"] = sum(row["rank"] == 1 for row in report["npx_rank1_gate_candidates"])
    report["npf_family_changed_rows"] = sum(not row["family_equal"] for row in report["npf_family_checks"])
    report["npf_family_changed_in_changed_lists"] = sum(
        not row["family_equal"] and row["npf_changed_list"] for row in report["npf_family_checks"]
    )

    # Show stage movement for every identity mismatch, including exact visible-truth identity for m_06e13d.
    movements = []
    for mid in pre_npx:
        for rank, smi in enumerate(pre_npx[mid], 1):
            rk, ok = raw_key(smi), official_key(smi)
            if rk == ok:
                continue
            movements.append({
                "molecule_id": mid,
                "input_rank": rank,
                "post_npx_rank": ranks(post_npx[mid]).get(smi),
                "post_npf_rank": ranks(post_npf[mid]).get(smi),
                "pre_e180x_rank": ranks(post_npf[mid]).get(smi),
                "before_vt_rank": ranks(before_vt[mid]).get(smi),
                "final_rank": ranks(final[mid]).get(smi),
                "raw14": rk,
                "official14": ok,
                "npx_input_changed": mid in report["stages"]["npx"]["changed_ids"],
                "npf_changed": mid in report["stages"]["npf"]["changed_ids"],
            })
    report["mismatch_movements"] = movements

    (OUT / "ideas4_b_late_identity_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
