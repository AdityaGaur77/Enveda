"""AN-KEY question 1: official-identity collisions and score_key mismatches.

Reads the real v66 SIM rank_rows/final lists, an_hedge's real merged lists, and the
only two local kaggle/**/submission.csv files. Writes one JSON under analysis/deepseek/work.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import rdkit

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
F47 = ROOT / "analysis/formulainj/_frozen/cells/f47.py"
CHEM = ROOT / "ext/ahmedberatozer__casmi26-v3-models/code/casmi/chem.py"
sys.path.insert(0, str(F47.parent))
from f47 import canonicalize_smiles_to_ik14, metric_identity  # noqa: E402

spec = importlib.util.spec_from_file_location("an_key_deployed_chem", CHEM)
chem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chem)


@lru_cache(maxsize=300000)
def official(smi: str):
    return canonicalize_smiles_to_ik14(smi)


@lru_cache(maxsize=300000)
def official_tuple(smi: str):
    return metric_identity(smi)


@lru_cache(maxsize=300000)
def current(smi: str):
    return chem.score_key(smi)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(name: str, lists: list[dict], note: str, max_examples: int = 40) -> dict:
    out = dict(population=name, note=note, n_lists=len(lists), n_rows=0,
               length_counts={}, n_invalid_rows=0, n_lists_with_invalid=0,
               n_lists_with_collisions=0, n_collision_groups=0, n_collision_pairs=0,
               n_excess_slots=0, n_lists_rank1_in_collision=0,
               n_lists_with_tuple_collisions=0, n_tuple_excess_slots=0,
               n_lists_with_current_collisions=0, n_current_excess_slots=0,
               n_rank1_key_mismatch=0, n_rank1_valid_key_mismatch=0,
               n_rank1_invalid=0, n_row_key_mismatch=0, n_row_valid_key_mismatch=0,
               n_rank1_stored_key_mismatch=0, n_row_stored_key_mismatch=0,
               n_rows_with_stored_key=0, unique_smiles=0, unique_smiles_key_mismatch=0,
               collision_examples=[], key_mismatch_examples=[], short_lists=[])
    all_smiles = set()
    for item in lists:
        mid = str(item["mid"])
        smis = [str(s) for s in item["smiles"]]
        stored = item.get("stored_keys")
        out["n_rows"] += len(smis)
        out["length_counts"][str(len(smis))] = out["length_counts"].get(str(len(smis)), 0) + 1
        if len(smis) < 25:
            out["short_lists"].append(dict(mid=mid, n=len(smis)))
        offs = [official(s) for s in smis]
        curs = [current(s) for s in smis]
        tuples = [official_tuple(s) for s in smis]
        all_smiles.update(smis)

        valid = [k for k in offs if k is not None]
        counts = Counter(valid)
        collisions = {k: n for k, n in counts.items() if n > 1}
        excess = len(valid) - len(counts)
        out["n_lists_with_collisions"] += bool(collisions)
        out["n_collision_groups"] += len(collisions)
        out["n_collision_pairs"] += sum(n * (n - 1) // 2 for n in collisions.values())
        out["n_excess_slots"] += excess
        n_invalid = sum(k is None for k in offs)
        out["n_invalid_rows"] += n_invalid
        out["n_lists_with_invalid"] += n_invalid > 0

        tvalid = [k for k in tuples if k is not None]
        tc = Counter(tvalid)
        out["n_lists_with_tuple_collisions"] += any(n > 1 for n in tc.values())
        out["n_tuple_excess_slots"] += len(tvalid) - len(tc)
        cvalid = [k for k in curs if k is not None]
        cc = Counter(cvalid)
        out["n_lists_with_current_collisions"] += any(n > 1 for n in cc.values())
        out["n_current_excess_slots"] += len(cvalid) - len(cc)

        if smis:
            out["n_rank1_invalid"] += offs[0] is None
            out["n_rank1_key_mismatch"] += offs[0] != curs[0]
            out["n_rank1_valid_key_mismatch"] += (
                offs[0] is not None and curs[0] is not None and offs[0] != curs[0])
            if offs[0] is not None and counts.get(offs[0], 0) > 1:
                out["n_lists_rank1_in_collision"] += 1
            if stored is not None:
                out["n_rank1_stored_key_mismatch"] += str(stored[0]) != str(offs[0])

        for rank, (smi, off, cur) in enumerate(zip(smis, offs, curs), 1):
            mismatch = off != cur
            out["n_row_key_mismatch"] += mismatch
            out["n_row_valid_key_mismatch"] += off is not None and cur is not None and mismatch
            if stored is not None:
                out["n_rows_with_stored_key"] += 1
                out["n_row_stored_key_mismatch"] += str(stored[rank - 1]) != str(off)
            if mismatch and len(out["key_mismatch_examples"]) < max_examples:
                out["key_mismatch_examples"].append(dict(
                    mid=mid, rank=rank, smiles=smi, score_key=cur, official_ik14=off,
                    stored_key=(str(stored[rank - 1]) if stored is not None else None)))
        if collisions and len(out["collision_examples"]) < max_examples:
            for key in sorted(collisions):
                ranks = [i + 1 for i, k in enumerate(offs) if k == key]
                out["collision_examples"].append(dict(
                    mid=mid, official_ik14=key, ranks=ranks,
                    smiles=[smis[i - 1] for i in ranks],
                    score_keys=[curs[i - 1] for i in ranks]))
                if len(out["collision_examples"]) >= max_examples:
                    break
    out["unique_smiles"] = len(all_smiles)
    out["unique_smiles_key_mismatch"] = sum(official(s) != current(s) for s in all_smiles)
    out["rates"] = dict(
        lists_with_collisions=(out["n_lists_with_collisions"] / len(lists) if lists else None),
        excess_slots_per_list=(out["n_excess_slots"] / len(lists) if lists else None),
        excess_slots_per_row=(out["n_excess_slots"] / out["n_rows"] if out["n_rows"] else None),
        rank1_key_mismatch=(out["n_rank1_key_mismatch"] / len(lists) if lists else None),
        row_key_mismatch=(out["n_row_key_mismatch"] / out["n_rows"] if out["n_rows"] else None),
        unique_smiles_key_mismatch=(out["unique_smiles_key_mismatch"] / len(all_smiles) if all_smiles else None))
    return out


def main():
    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").assign(input_shard=k)
                    for k in range(3)], ignore_index=True)
    base = []
    for mid, g in rk.groupby("mid", sort=True):
        g = g[g.final_rank <= 25].sort_values("final_rank")
        base.append(dict(mid=str(mid), smiles=g.smiles.astype(str).tolist(),
                         stored_keys=g.key.astype(str).tolist()))
    base_by_mid = {x["mid"]: x for x in base}

    hedge_path = W / "an_hedge_b_warm.json"
    hedge = json.loads(hedge_path.read_text(encoding="utf-8"))
    merged = [dict(mid=str(r["key"]), smiles=[str(s) for s in r["merged25"]])
              for r in hedge["rows"] if r.get("status") == "ok"]
    merged_all = [dict(mid=str(r["key"]), smiles=[str(s) for s in r["merged25"]])
                  for r in hedge["rows"]]

    nn_path = ROOT / "kaggle/nn480-ctrl/out/submission.csv"
    nn = pd.read_csv(nn_path, dtype=str, keep_default_na=False)
    verification = json.loads((nn_path.parent / "experiment_verification.json").read_text())
    active = set(verification["processed_ids"])
    nn_lists = [dict(mid=str(r.molecule_id), smiles=str(r.smiles).split(";")[:25])
                for r in nn.itertuples(index=False)]
    nn_active = [x for x in nn_lists if x["mid"] in active]

    p487_path = ROOT / "kaggle/p487_out/submission.csv"
    p487 = pd.read_csv(p487_path, dtype=str, keep_default_na=False)
    p487_lists = [dict(mid=str(r.molecule_id), smiles=str(r.smiles).split(";")[:25])
                  for r in p487.itertuples(index=False)]

    # Further local commit CSVs: 12 visible smoke molecules each, real 25-lists. p524 has no
    # output directory on disk, so these are the only commit-run lists available beyond nn480.
    extra_csv = []
    for rel in ("work/mist_cell_test/submission.csv",
                "work/klogs/casmi26-nn480-v2np/submission.csv",
                "work/sub_casmi26-v52-frag10/submission.csv"):
        frame = pd.read_csv(ROOT / rel, dtype=str, keep_default_na=False)
        for r in frame.itertuples(index=False):
            smis = str(r.smiles).split(";")
            if len(smis) >= 25:
                extra_csv.append(dict(mid=f"{rel}:{r.molecule_id}", smiles=smis[:25]))

    results = [
        audit("sim_base_final_rank", base,
              "348 v66 SIM lists reconstructed from rank_rows.final_rank<=25; two short lists are not padded."),
        audit("sim_hedge_merged_ok307", merged,
              "The 307 status=ok real final-25 analogue-merged lists from an_hedge_b_warm.json."),
        audit("sim_hedge_all348_supplement", merged_all,
              "All hedge rows, including no-anchor/error rows whose list is the unchanged base list."),
        audit("nn480_processed12", nn_active,
              "Only the 12 processed_ids certified by experiment_verification.json; visible smoke, no generalization score."),
        audit("nn480_all400_supplement", nn_lists,
              "All commit CSV rows: 12 processed plus 388 unprocessed/placeholder rows; not a pure processed population."),
        audit("local_commit_csvs_36", extra_csv,
              "Real 25-lists from three further local commit CSVs (12 visible molecules each); p524 has no output on disk."),
        audit("p487_dummy_fast_commit_excluded", p487_lists,
              "Documented unique dummy SMILES from a fast commit; excluded from every real-list headline."),
    ]
    payload = dict(
        rdkit=rdkit.__version__,
        official_source=str(F47.relative_to(ROOT)), official_sha256=sha(F47),
        score_key_source=str(CHEM.relative_to(ROOT)), score_key_sha256=sha(CHEM),
        definition="Chem.MolFromSmiles; Chem.RemoveStereochemistry; TautomerEnumerator.Canonicalize; MolToInchiKey[:14]",
        inputs=dict(rank_rows=[str((ROOT / f"work/out_v66-sim{k}/rank_rows.parquet").relative_to(ROOT)) for k in range(3)],
                    hedge=str(hedge_path.relative_to(ROOT)), nn480=str(nn_path.relative_to(ROOT)),
                    p487=str(p487_path.relative_to(ROOT)),
                    extra_commit_csvs=["work/mist_cell_test/submission.csv",
                                       "work/klogs/casmi26-nn480-v2np/submission.csv",
                                       "work/sub_casmi26-v52-frag10/submission.csv"],
                    p524_output_exists=(ROOT / "kaggle/p524/output").exists()),
        rank_rows=dict(rows=len(rk), molecules=int(rk.mid.nunique()),
                       final_rows=int((rk.final_rank <= 25).sum())),
        results=results)
    dest = W / "an_key_bookkeeping.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("official:", payload["definition"])
    for r in results:
        print("\n", r["population"], "n", r["n_lists"], "rows", r["n_rows"], "lengths", r["length_counts"])
        print(" collisions lists/groups/excess/rank1-in-collision:",
              r["n_lists_with_collisions"], r["n_collision_groups"], r["n_excess_slots"],
              r["n_lists_rank1_in_collision"])
        print(" score_key mismatch rank1/rows/unique:", r["n_rank1_key_mismatch"],
              r["n_row_key_mismatch"], r["unique_smiles_key_mismatch"], "/", r["unique_smiles"])
        print(" stored-key mismatch rank1/rows:", r["n_rank1_stored_key_mismatch"],
              r["n_row_stored_key_mismatch"], "invalid", r["n_invalid_rows"])
        print(" tuple excess", r["n_tuple_excess_slots"], "current-key excess", r["n_current_excess_slots"])
    print("\nsaved", dest)


if __name__ == "__main__":
    main()
