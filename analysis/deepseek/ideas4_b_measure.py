from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
TE = rdMolStandardize.TautomerEnumerator()
VCACHE: dict[str, dict] = {}


def variants(smiles: str):
    if smiles in VCACHE:
        return VCACHE[smiles]
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return {"raw14": None, "taut14": None, "official14": None, "formula": None,
                "charge": None, "fragments": None, "isotopes": 0}
    raw = Chem.MolToInchiKey(m)[:14]
    mt = Chem.Mol(m)
    Chem.RemoveStereochemistry(mt)
    taut = Chem.MolToInchiKey(TE.Canonicalize(mt))[:14]
    mraw = Chem.Mol(m)
    taut_before = Chem.MolToInchiKey(TE.Canonicalize(mraw))[:14]
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    return {
        "raw14": raw,
        "taut14": taut_before,
        "official14": taut,
        "formula": CalcMolFormula(m),
        "charge": Chem.GetFormalCharge(m),
        "fragments": len(Chem.GetMolFrags(m)),
        "isotopes": sum(a.GetIsotope() > 0 for a in m.GetAtoms()),
    }


def audit_lists(lists: dict[str, dict[str, list[str]]]):
    rows = []
    for mid, obj in lists.items():
        smis = obj.get("smiles") or []
        for rank, smi in enumerate(smis, 1):
            v = variants(smi)
            v.update(molecule_id=mid, rank=rank, smiles=smi)
            rows.append(v)
    df = pd.DataFrame(rows)
    print("LIST_ROWS", len(df), "LISTS", df.molecule_id.nunique())
    for col in ("official14", "taut14", "raw14"):
        dup = df.groupby(["molecule_id", col]).size()
        collisions = dup[dup > 1]
        excess = int((collisions - 1).sum())
        print("DUP", col, "lists", int(collisions.reset_index().molecule_id.nunique()),
              "groups", len(collisions), "excess", excess)
        if len(collisions):
            print(collisions.reset_index(name="n").sort_values(["molecule_id", col]).to_string(index=False))
    base = df[df["rank"] <= 25]
    for a, b in (("official14", "raw14"), ("official14", "taut14")):
        neq = base[base[a].notna() & base[b].notna() & (base[a] != base[b])]
        print("MISMATCH", a, b, "rows", len(neq), "lists", neq.molecule_id.nunique())
        if len(neq):
            print(neq[["molecule_id", "rank", "smiles", a, b]].to_string(index=False))
    print("CHARGED", int((base.charge.fillna(0) != 0).sum()), "MULTIFRAG", int((base.fragments.fillna(0) > 1).sum()),
          "ISOTOPE", int((base.isotopes.fillna(0) > 0).sum()))
    return df


def main():
    test_path = ROOT / "data" / "test.parquet"
    train_path = ROOT / "data" / "train.parquet"
    test = pd.read_parquet(test_path)
    import pyarrow.parquet as pq
    train_meta = pq.ParquetFile(train_path).metadata
    train_cols = pq.read_schema(train_path).names
    print("RDKIT", __import__("rdkit").__version__)
    print("TEST_SHAPE", test.shape, "COLS", list(test.columns))
    print("TEST_MOLECULES", test.molecule_id.astype(str).nunique())
    print("TRAIN_SHAPE", (train_meta.num_rows, train_meta.num_columns), "COLS", train_cols)
    if "adduct" in test:
        print("TEST_ADDUCTS", test.adduct.astype(str).value_counts().to_dict())
    if "ionization_mode" in test:
        print("TEST_MODES", test.ionization_mode.astype(str).value_counts().to_dict())

    p = ROOT / "work" / "p524_out" / "eng_lists.json"
    if p.is_file():
        print("ENG_LISTS", p)
        audit_lists(json.loads(p.read_text(encoding="utf-8")))

    for cand in [
        ROOT / "analysis" / "deepseek" / "p524_kaggle_out" / "submission.csv",
        ROOT / "analysis" / "deepseek" / "p524_kaggle_out" / "baseline_submission.csv",
        ROOT / "analysis" / "deepseek" / "p524_kaggle_out" / "work" / "submission.csv",
    ]:
        if cand.is_file():
            print("FINAL_SUBMISSION", cand)
            sub = pd.read_csv(cand, dtype=str, keep_default_na=False)
            lists = {str(m): {"smiles": s.split(";")} for m, s in zip(sub.molecule_id, sub.smiles)}
            audit_lists(lists)


if __name__ == "__main__":
    main()
