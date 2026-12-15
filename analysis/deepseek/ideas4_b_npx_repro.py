from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "deepseek" / "p524_kaggle_out"
CELL = ROOT / "analysis" / "outside" / "p524_decoded" / "cell_23.py"
TE = rdMolStandardize.TautomerEnumerator()


def load_cell():
    spec = importlib.util.spec_from_file_location("p524_cell23", CELL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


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


def read_sub(name: str) -> dict[str, list[str]]:
    frame = pd.read_csv(OUT / name, dtype=str, keep_default_na=False)
    return {str(mid): joined.split(";") for mid, joined in zip(frame.molecule_id, frame.smiles)}


def main() -> None:
    module = load_cell()
    train_path = ROOT / "data/train.parquet"
    npath = OUT / "natural_product_knowledge_table/natural_products.parquet"
    pool_path = ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet"

    def locate(inp_root, name, *, required=True):
        paths = {"train.parquet": train_path, "natural_products.parquet": npath, "pool_meta.parquet": pool_path}
        if name not in paths:
            if required:
                raise FileNotFoundError(name)
            return None
        return paths[name]

    module._npx_locate = locate
    model, feats, table, info = module.npx_train(train_path, OUT, n=25_000, deadline=None, seed=0)
    print("TRAIN", json.dumps(info, sort_keys=True))

    table_df = pd.read_parquet(npath, columns=["ik14", "scorer_key"])
    examples = set(
        pq.read_table(train_path, columns=["ingest_lib", "inchikey14"])
        .to_pandas()
        .query("ingest_lib == 'enveda-np-examples'")["inchikey14"]
        .dropna()
        .astype(str)
    )
    pool = pq.read_table(pool_path, columns=["key", "src"]).to_pandas()
    pool_nat = set(pool.loc[pool.src >= 2, "key"].dropna().astype(str))
    deployed_table = set(table_df.ik14.dropna().astype(str)) | examples | pool_nat
    scorer_table = set(table_df.scorer_key.dropna().astype(str)) | examples | pool_nat

    before = read_sub("submission_pre_npx.csv")
    after = read_sub("submission_pre_npf.csv")
    unique = sorted({smi for cands in before.values() for smi in cands})
    X = []
    for smi in unique:
        value = feats(smi)
        if value is None:
            raise RuntimeError(f"unscoreable candidate {smi}")
        X.append(value)
    probs = model.predict_proba(np.stack(X))[:, 1]
    prob_map = dict(zip(unique, map(float, probs)))

    variants: dict[str, dict[str, list[str]]] = {}
    for name, keyer, keyset in [
        ("deployed_raw", raw_key, deployed_table),
        ("official_scorer", official_key, scorer_table),
        ("official_deployed_table", official_key, deployed_table),
    ]:
        output = {}
        for mid, cands in before.items():
            p = [prob_map[smi] for smi in cands]
            in_table = [keyer(smi) in keyset for smi in cands]
            output[mid] = module.npx_reorder(cands, p, in_table)
        variants[name] = output

    report: dict = {
        "training": info,
        "table_counts": {
            "deployed": len(deployed_table),
            "scorer": len(scorer_table),
            "unique_candidates": len(unique),
        },
        "variants": {},
        "m01e922_top5": [],
    }
    for name, output in variants.items():
        report["variants"][name] = {
            "changed_lists_vs_input": sum(output[mid] != before[mid] for mid in before),
            "top1_changed_vs_input": sum(output[mid][0] != before[mid][0] for mid in before),
            "changed_lists_vs_deployed": sum(output[mid] != variants["deployed_raw"][mid] for mid in before),
            "top1_changed_vs_deployed": sum(output[mid][0] != variants["deployed_raw"][mid][0] for mid in before),
            "output_changed_lists": [
                mid for mid in before if output[mid] != variants["deployed_raw"][mid]
            ],
        }

    mid = "m_01e922"
    for rank, smi in enumerate(before[mid][:5], 1):
        rk, ok = raw_key(smi), official_key(smi)
        report["m01e922_top5"].append({
            "rank": rank,
            "smiles": smi,
            "raw14": rk,
            "official14": ok,
            "p_np": prob_map[smi],
            "raw_in_deployed_table": rk in deployed_table,
            "official_in_deployed_table": ok in deployed_table,
            "official_in_scorer_table": ok in scorer_table,
            "deployed_rank_after": variants["deployed_raw"][mid].index(smi) + 1,
            "official_scorer_rank_after": variants["official_scorer"][mid].index(smi) + 1,
        })

    # The observed stage output is a stronger validation than a local refit equality check.
    report["observed_stage"] = {
        "changed_lists": sum(after[mid] != before[mid] for mid in before),
        "top1_changed": sum(after[mid][0] != before[mid][0] for mid in before),
        "local_deployed_changed_lists": sum(variants["deployed_raw"][mid] != before[mid] for mid in before),
        "local_deployed_top1_changed": sum(variants["deployed_raw"][mid][0] != before[mid][0] for mid in before),
        "local_matches_observed_lists": sum(variants["deployed_raw"][mid] == after[mid] for mid in before),
        "local_matches_observed_top1": sum(variants["deployed_raw"][mid][0] == after[mid][0] for mid in before),
    }

    (OUT / "ideas4_b_npx_repro.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
