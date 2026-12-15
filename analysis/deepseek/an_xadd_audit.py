"""AN_XADD parity, leak, coverage, and result tables. Local artifacts only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
DS = ROOT / "analysis/deepseek"
W = DS / "work"
RDLogger.DisableLog("rdApp.*")
TE = rdMolStandardize.TautomerEnumerator()


def canon_ik14(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(TE.Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_comp(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    counts = {}
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "H":
            counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
    return tuple(sorted(counts.items()))


def metric_identity(smiles):
    key = canon_ik14(smiles)
    return (key, heavy_comp(smiles)) if key else None


def truth_smiles():
    pop = pd.read_parquet(W / "big_depth_population.parquet")
    keys = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
    mapping = dict(zip(keys.key.astype(str), keys.smiles.astype(str)))
    missing = set(pop.key.astype(str)) - set(mapping)
    if missing:
        for batch in pq.ParquetFile(ROOT / "data/train.parquet").iter_batches(
                batch_size=50000, columns=["inchikey14", "normalized_smiles"]):
            frame = batch.to_pandas()
            frame = frame[frame.inchikey14.astype(str).isin(missing)]
            for key, smi in zip(frame.inchikey14.astype(str), frame.normalized_smiles.astype(str)):
                mapping.setdefault(str(key), str(smi))
            if not missing - set(mapping):
                break
    return {str(r.key): mapping.get(str(r.key)) for r in pop.itertuples(index=False)}


def parity(scenario, anchors):
    name = {"warm": "analog_deployed_neighbors.parquet", "cold": "an_cold_enveda_neighbors.parquet",
            "colder": "an_cold2_neighbors.parquet"}[scenario]
    old = pd.read_parquet(W / name)
    new = anchors[anchors.arm == "native"]
    left = old[["key", "prank", "libkey", "modcos"]].copy()
    right = new[["key", "prank", "libkey", "modcos"]].copy()
    merged = left.merge(right, on=["key", "prank", "libkey"], how="outer", suffixes=("_old", "_new"), indicator=True)
    both = merged[merged._merge == "both"]
    return dict(reference=name, old_rows=len(old), new_rows=len(new),
                exact_key_rank_rows=int((merged._merge == "both").sum()),
                old_only=int((merged._merge == "left_only").sum()),
                new_only=int((merged._merge == "right_only").sum()),
                max_abs_cosine_difference=float((both.modcos_old - both.modcos_new).abs().max()) if len(both) else None)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["warm", "cold", "colder"])
    a = ap.parse_args()
    truths = truth_smiles()
    truth_ids = {k: metric_identity(s) for k, s in truths.items() if s}
    result = {"truth_smiles": len(truth_ids), "scenarios": {}}
    for scenario in a.scenarios:
        path = W / ("an_xadd_anchors_%s.parquet" % scenario)
        if not path.exists():
            print("skip missing", path)
            continue
        anchors = pd.read_parquet(path)
        entry = {"parity": parity(scenario, anchors), "arms": {}}
        native_pairs = set(map(tuple, anchors[anchors.arm == "native"][["key", "libkey"]].to_numpy()))
        for arm, frame in anchors.groupby("arm"):
            pairs = set(map(tuple, frame[["key", "libkey"]].to_numpy()))
            entry["arms"][arm] = {
                "anchors": len(frame), "queries": int(frame.key.nunique()),
                "cross_anchors": int((frame.qadd != frame.ladd).sum()),
                "cross_queries": int(frame.loc[frame.qadd != frame.ladd, "key"].nunique()),
                "other_form_only_anchors": int(((frame.qadd != frame.ladd) & ~frame.native_library_key).sum()),
                "extra_query_structure_anchors_vs_native": len(pairs - native_pairs),
                "displaced_native_anchors": len(native_pairs - pairs),
                "new_query_coverage_vs_native": int(len(set(frame.key) - set(anchors.loc[anchors.arm == "native", "key"]))),
            }
        hits = dict(same_metric=0, same_canon=0, raw_key=0)
        leak_rows = []
        for r in anchors.itertuples(index=False):
            truth = truth_ids.get(str(r.key))
            ck = canon_ik14(str(r.smiles))
            same_metric = truth is not None and metric_identity(str(r.smiles)) == truth
            same_canon = truth is not None and ck == truth[0]
            raw_key = str(r.libkey) == str(r.key)
            hits["same_metric"] += int(same_metric)
            hits["same_canon"] += int(same_canon)
            hits["raw_key"] += int(raw_key)
            if same_metric or same_canon or raw_key:
                leak_rows.append(dict(scenario=scenario, arm=r.arm, key=r.key, libkey=r.libkey,
                                      same_metric=same_metric, same_canon=same_canon, raw_key=raw_key))
        entry["leak_hits"] = hits
        entry["leak_rows"] = leak_rows

        raw = pd.read_parquet(W / ("an_xadd_raw_%s.parquet" % scenario))
        pair = raw.groupby(["qadd", "ladd"]).agg(raw_edges=("libkey", "size"), raw_queries=("key", "nunique"),
                                                 raw_structures=("libkey", "nunique"),
                                                 median_cosine=("modcos", "median")).reset_index()
        selected = anchors[(anchors.arm == "all") & (anchors.qadd != anchors.ladd)]
        if len(selected):
            sel = selected.groupby(["qadd", "ladd"]).agg(selected_anchors=("libkey", "size"),
                                                          selected_queries=("key", "nunique"),
                                                          selected_other_form_only=("native_library_key",
                                                                                    lambda x: int((~x).sum())),
                                                          selected_median_cosine=("modcos", "median")).reset_index()
            pair = pair.merge(sel, on=["qadd", "ladd"], how="left")
        entry["pair_table"] = pair.to_dict("records")
        retrieval_path = W / ("an_xadd_retrieval_%s.json" % scenario)
        if retrieval_path.exists():
            entry["retrieval"] = json.loads(retrieval_path.read_text(encoding="utf-8"))
        result["scenarios"][scenario] = entry
        print(scenario, json.dumps({k: v for k, v in entry.items() if k not in ("pair_table", "leak_rows", "retrieval")}, indent=2))
        print(pair.to_string(index=False))

    score_path = W / "an_xadd_scores.json"
    if score_path.exists():
        scores = json.loads(score_path.read_text(encoding="utf-8"))
        result["score_summary"] = scores["summary"]
        rows = scores["rows"]
        changes = []
        for scenario in a.scenarios:
            if scenario not in scores["summary"]:
                continue
            for r in rows:
                base = r[scenario + "__native__rr25"]
                for arm in ("all", "orphan"):
                    delta = r[scenario + "__" + arm + "__rr25"] - base
                    if abs(delta) > 1e-12:
                        changes.append(dict(scenario=scenario, arm=arm, key=r["key"], delta_rr25=delta,
                                            native_rank=r[scenario + "__native__rank_exact"],
                                            arm_rank=r[scenario + "__" + arm + "__rank_exact"],
                                            native_vote=r[scenario + "__native__truth_vote"],
                                            arm_vote=r[scenario + "__" + arm + "__truth_vote"],
                                            best_pair=r.get(scenario + "__" + arm + "__truth_best_pair"),
                                            best_libkey=r.get(scenario + "__" + arm + "__truth_best_libkey")))
        result["rr_changes"] = changes
        print("RR changes")
        print(pd.DataFrame(changes).to_string(index=False) if changes else "none")
    out = W / "an_xadd_audit.json"
    out.write_text(json.dumps(result, indent=2,
                              default=lambda o: o.item() if isinstance(o, np.generic) else str(o)),
                   encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
