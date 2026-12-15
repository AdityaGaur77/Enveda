from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "deepseek" / "p524_kaggle_out"
TE = rdMolStandardize.TautomerEnumerator()
SNAPSHOTS = [
    "submission_e004_control.csv",
    "submission_pre_apex_extlib.csv",
    "submission_pre_p5tail.csv",
    "submission_pre_fr325.csv",
    "submission_pre_aprior.csv",
    "submission_pre_uniq.csv",
    "submission_pre_npx.csv",
    "submission_pre_npf.csv",
    "submission_pre_e180x.csv",
    "submission_before_vt.csv",
    "submission.csv",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_key(smiles: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smiles)
        return Chem.MolToInchiKey(mol)[:14] or None if mol is not None else None
    except Exception:
        return None


def official_key(smiles: str) -> str | None:
    try:
        mol = Chem.MolFromSmiles(smiles)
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
    e180 = set(train.loc[train.ingest_lib == "enveda-180", "inchikey14"].dropna().astype(str))
    other = set(train.loc[~train.ingest_lib.isin(["enveda-180", "enveda-np-examples"]), "inchikey14"].dropna().astype(str))
    examples = set(train.loc[train.ingest_lib == "enveda-np-examples", "inchikey14"].dropna().astype(str))

    pool = pq.read_table(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet", columns=["key", "src"]).to_pandas()
    pool_nat = set(pool.loc[pool.src >= 2, "key"].dropna().astype(str))
    npath = OUT / "natural_product_knowledge_table/natural_products.parquet"
    ncols = pq.read_schema(npath).names
    natdf = pq.read_table(npath, columns=[c for c in ("ik14", "scorer_key", "smiles", "np_pathway") if c in ncols]).to_pandas()
    nat_ik14 = set(natdf.ik14.dropna().astype(str)) if "ik14" in natdf else set()
    nat_scorer = set(natdf.scorer_key.dropna().astype(str)) if "scorer_key" in natdf else set()
    natural = pool_nat | nat_ik14 | nat_scorer
    tier_a = e180 - natural
    tier_b = (other - e180) - natural
    npx_table = (nat_ik14 | examples | pool_nat)

    fam_of: dict[str, str] = {}
    if "np_pathway" in natdf:
        for key, value in zip(natdf.ik14.astype(str), natdf.np_pathway):
            value = str(value)
            if key in fam_of or value in {"", "nan", "None"}:
                continue
            family = value.replace("[", "").replace("]", "").replace("'", "").split("|")[0].split(";")[0].split(",")[0].strip()
            if family:
                fam_of[key] = family

    snapshots: dict[str, dict[str, list[str]]] = {}
    for name in SNAPSHOTS:
        path = OUT / name
        if path.is_file():
            snapshots[name] = read_sub(path)

    rows: list[dict] = []
    for snapshot, lists in snapshots.items():
        for mid, cands in lists.items():
            rkeys = [raw_key(smi) for smi in cands]
            okeys = [official_key(smi) for smi in cands]
            for rank, (smi, rk, ok) in enumerate(zip(cands, rkeys, okeys), 1):
                rows.append({
                    "snapshot": snapshot,
                    "molecule_id": mid,
                    "rank": rank,
                    "smiles": smi,
                    "raw14": rk,
                    "official14": ok,
                    "mismatch": rk != ok,
                    "raw_tier_a": rk in tier_a,
                    "raw_tier_b": rk in tier_b,
                    "official_tier_a_rawsets": ok in tier_a,
                    "official_tier_b_rawsets": ok in tier_b,
                    "raw_npx_table": rk in npx_table,
                    "official_npx_table": ok in npx_table,
                    "raw_npf_family": fam_of.get(rk),
                    "official_npf_family": fam_of.get(ok),
                    "raw_e180": rk in e180,
                    "official_e180_rawsets": ok in e180,
                    "raw_other": rk in other,
                    "official_other_rawsets": ok in other,
                    "raw_natural": rk in natural,
                    "official_natural": ok in natural,
                })
    frame = pd.DataFrame(rows)
    frame.to_parquet(OUT / "ideas4_b_final_candidates.parquet", index=False)

    summary: dict = {
        "set_counts": {
            "e180": len(e180),
            "other": len(other),
            "examples": len(examples),
            "pool_nat": len(pool_nat),
            "natural": len(natural),
            "tier_a": len(tier_a),
            "tier_b": len(tier_b),
            "npx_table": len(npx_table),
            "npf_families": len(fam_of),
        },
        "snapshots": {},
    }

    for snapshot, lists in snapshots.items():
        subrows = frame[frame.snapshot == snapshot]
        mismatch = subrows[subrows.mismatch]
        official_dups = []
        raw_dups = []
        for mid, cands in lists.items():
            okeys = [official_key(smi) for smi in cands]
            rkeys = [raw_key(smi) for smi in cands]
            oc = Counter(k for k in okeys if k is not None)
            rc = Counter(k for k in rkeys if k is not None)
            official_dups.extend((mid, key, count) for key, count in oc.items() if count > 1)
            raw_dups.extend((mid, key, count) for key, count in rc.items() if count > 1)
        summary["snapshots"][snapshot] = {
            "sha256": sha256(OUT / snapshot),
            "rows": len(lists),
            "candidate_rows": len(subrows),
            "real_lists": sum(len(cands) > 1 for cands in lists.values()),
            "mismatch_rows": int(len(mismatch)),
            "mismatch_lists": int(mismatch.molecule_id.nunique()),
            "rank1_mismatch_rows": int(mismatch["rank"].eq(1).sum()),
            "official_duplicate_groups": len(official_dups),
            "raw_duplicate_groups": len(raw_dups),
            "mismatch_tier_decision_rows": int((mismatch.raw_tier_a != mismatch.official_tier_a_rawsets).sum() + (mismatch.raw_tier_b != mismatch.official_tier_b_rawsets).sum()),
            "mismatch_npx_table_rows": int((mismatch.raw_npx_table != mismatch.official_npx_table).sum()),
            "mismatch_npf_family_rows": int((mismatch.raw_npf_family.fillna("") != mismatch.official_npf_family.fillna("")).sum()),
        }

    # Exact E180X replacement at its exact input: use official candidate identities against the deployed raw sets.
    pre = snapshots["submission_pre_e180x.csv"]
    raw_out: dict[str, list[str]] = {}
    official_out: dict[str, list[str]] = {}
    for mid, cands in pre.items():
        rkeys = [raw_key(smi) for smi in cands]
        okeys = [official_key(smi) for smi in cands]
        raw_out[mid] = ex_reorder(cands, rkeys, tier_a, tier_b)
        official_out[mid] = ex_reorder(cands, okeys, tier_a, tier_b)
    summary["e180x_exact_input_replacement"] = {
        "raw_changed_lists": sum(raw_out[mid] != pre[mid] for mid in pre),
        "raw_top1_changed": sum(raw_out[mid][0] != pre[mid][0] for mid in pre),
        "official_changed_lists": sum(official_out[mid] != pre[mid] for mid in pre),
        "official_top1_changed": sum(official_out[mid][0] != pre[mid][0] for mid in pre),
        "official_vs_raw_changed_lists": sum(official_out[mid] != raw_out[mid] for mid in pre),
        "official_vs_raw_top1_changed": sum(official_out[mid][0] != raw_out[mid][0] for mid in pre),
        "official_vs_raw_changed_rows": sum(official_out[mid] != raw_out[mid] for mid in pre),
    }

    # Candidate-set and exact-rank changes between E180X input and final.
    final = snapshots["submission.csv"]
    set_changed = []
    rank_changed = []
    for mid in pre:
        if set(pre[mid]) != set(final[mid]):
            set_changed.append(mid)
        if pre[mid] != final[mid]:
            rank_changed.append(mid)
    summary["pre_e180x_to_final"] = {
        "candidate_set_changed_lists": len(set_changed),
        "order_changed_lists": len(rank_changed),
        "candidate_set_changed_ids": set_changed,
    }

    # Print only consequential mismatch rows and concise summaries.
    print(json.dumps(summary, indent=2))
    print("\nMISMATCHES BY SNAPSHOT")
    for snapshot in snapshots:
        bad = frame[(frame.snapshot == snapshot) & frame.mismatch]
        print(snapshot, len(bad), bad.molecule_id.nunique(), "rank1", int(bad["rank"].eq(1).sum()))
    print("\nFINAL MISMATCHES")
    cols = [
        "molecule_id", "rank", "smiles", "raw14", "official14", "raw_tier_a", "raw_tier_b",
        "official_tier_a_rawsets", "official_tier_b_rawsets", "raw_npx_table", "official_npx_table",
        "raw_npf_family", "official_npf_family",
    ]
    final_bad = frame[(frame.snapshot == "submission.csv") & frame.mismatch]
    print(final_bad[cols].to_string(index=False))
    print("\nPRE-E180X MISMATCHES")
    pre_bad = frame[(frame.snapshot == "submission_pre_e180x.csv") & frame.mismatch]
    print(pre_bad[cols].to_string(index=False))

    (OUT / "ideas4_b_final_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
