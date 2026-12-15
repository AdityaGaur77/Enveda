"""Cheap, leak-aware tests for TASK_CODEX1.

The v69-fair rows contain the final rank-25 list and the engine-1 feature rows.
The test only swaps the final rank 1 and rank 2, and it excludes every molecule
whose truth first-block InChIKey occurs in the MassSpecGym train fold.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUNS = range(3)


def md5_fit(mid: str) -> bool:
    return int(hashlib.md5(str(mid).encode("utf-8")).hexdigest(), 16) % 2 == 0


def load_pairs() -> tuple[pd.DataFrame, dict]:
    train = pd.read_csv(
        ROOT / "ext/massspecgym/MassSpecGym.tsv",
        sep="\t",
        usecols=["inchikey", "fold"],
    )
    msg_train = set(train.loc[train.fold.eq("train"), "inchikey"].astype(str).str[:14])
    parts = []
    for shard in RUNS:
        rank = pd.read_parquet(ROOT / f"work/out_v69-fair{shard}/rank_rows.parquet")
        eng = pd.read_parquet(ROOT / f"work/out_v69-fair{shard}/eng1_rows.parquet")
        feature_cols = [c for c in eng.columns if c.startswith("f_")]
        keep = ["mid", "key", "shard", *feature_cols]
        merged = rank.merge(
            eng[keep],
            on=["mid", "key", "shard"],
            how="left",
            validate="one_to_one",
        )
        parts.append(merged)
    frame = pd.concat(parts, ignore_index=True)
    truth = frame.loc[frame.is_truth.eq(1), ["mid", "key"]]
    clean_mids = set(truth.loc[~truth.key.astype(str).isin(msg_train), "mid"].astype(str))
    clean = frame[frame.mid.astype(str).isin(clean_mids) & frame.final_rank.isin([1, 2])].copy()
    clean["mid"] = clean.mid.astype(str)
    clean = clean.sort_values(["mid", "final_rank"], kind="stable")
    sizes = clean.groupby("mid", sort=False).size()
    if not sizes.eq(2).all():
        raise AssertionError(f"expected rank-1/rank-2 pair for every clean molecule: {sizes.value_counts().to_dict()}")
    r1 = clean[clean.final_rank.eq(1)].set_index("mid")
    r2 = clean[clean.final_rank.eq(2)].set_index("mid")
    out = pd.DataFrame(index=r1.index)
    out["fit"] = [md5_fit(mid) for mid in out.index]
    out["r1_truth"] = r1.is_truth.astype(bool).to_numpy()
    out["r2_truth"] = r2.is_truth.astype(bool).to_numpy()
    for name in [
        "f_model_views__sp_top3_frac",
        "f_frag2__mix_rank",
    ]:
        out[name + "_1"] = pd.to_numeric(r1[name], errors="coerce").to_numpy()
        out[name + "_2"] = pd.to_numeric(r2[name], errors="coerce").to_numpy()
    # mix_rank is a lower-is-better rank; express the challenger advantage in
    # the same higher-is-better direction as the other tested signals.
    out["frag_mix_rank_advantage_1"] = -out["f_frag2__mix_rank_1"]
    out["frag_mix_rank_advantage_2"] = -out["f_frag2__mix_rank_2"]
    out = out.reset_index(names="mid")
    meta = {
        "all_molecules": int(frame.mid.nunique()),
        "msg_train_truth_molecules": int(truth.loc[truth.key.astype(str).isin(msg_train), "mid"].nunique()),
        "clean_molecules": int(len(out)),
        "fit_molecules": int(out.fit.sum()),
        "test_molecules": int((~out.fit).sum()),
    }
    return out, meta


def choose_threshold(df: pd.DataFrame, feature: str, thresholds: list[float]) -> float:
    fit = df[df.fit].copy()
    delta = fit[feature + "_2"] - fit[feature + "_1"]
    best = None
    for threshold in thresholds:
        fire = delta.gt(threshold).fillna(False)
        gain = float(np.where(fire & fit.r2_truth, 0.5, 0.0).sum())
        gain -= float(np.where(fire & fit.r1_truth, 0.5, 0.0).sum())
        # Prefer a simpler, less aggressive gate on equal fit gain.
        score = (gain, -int(fire.sum()), -threshold)
        if best is None or score > best[0]:
            best = (score, threshold)
    assert best is not None
    return float(best[1])


def evaluate(df: pd.DataFrame, feature: str, threshold: float, mask: pd.Series) -> dict:
    d = df[mask].copy()
    delta = d[feature + "_2"] - d[feature + "_1"]
    fire = delta.gt(threshold).fillna(False).to_numpy()
    r1 = d.r1_truth.to_numpy(dtype=bool)
    r2 = d.r2_truth.to_numpy(dtype=bool)
    wins = int((fire & r2).sum())
    losses = int((fire & r1).sum())
    per_mol = np.where(fire & r2, 0.5, 0.0) - np.where(fire & r1, 0.5, 0.0)
    rng = np.random.default_rng(261205)
    if len(per_mol):
        boot = rng.choice(per_mol, size=(20000, len(per_mol)), replace=True).mean(axis=1)
        ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    else:
        ci = [0.0, 0.0]
    return {
        "n_molecules": int(len(d)),
        "fired": int(fire.sum()),
        "rank1_wins": wins,
        "rank1_losses": losses,
        "dMRR25": float(per_mol.mean()) if len(per_mol) else 0.0,
        "dMRR25_bootstrap95": ci,
    }


def main() -> None:
    pairs, meta = load_pairs()
    specs = {
        "view_top3_concentration": {
            "feature": "f_model_views__sp_top3_frac",
            "thresholds": [0.0, 0.02, 0.05, 0.10, 0.20],
        },
        "fragment_mix_discriminability": {
            "feature": "frag_mix_rank_advantage",
            "thresholds": [0.0, 0.02, 0.05, 0.10, 0.20],
        },
    }
    result = {"meta": meta, "ideas": {}}
    for name, spec in specs.items():
        threshold = choose_threshold(pairs, spec["feature"], spec["thresholds"])
        fit = evaluate(pairs, spec["feature"], threshold, pairs.fit)
        test = evaluate(pairs, spec["feature"], threshold, ~pairs.fit)
        all_rows = evaluate(pairs, spec["feature"], threshold, pd.Series(True, index=pairs.index))
        result["ideas"][name] = {
            "feature": spec["feature"],
            "selected_threshold_on_fit": threshold,
            "fit": fit,
            "test": test,
            "all_clean": all_rows,
        }
    (OUT / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
