"""Tautomer-variant audit for v69-fair top-five candidates.

Uses the clean CPU sanpier/casmi-spectrum-model-v1 validation checkpoint.  The
scorer is intentionally called once per RDKit tautomer so the measured spread
also catches any preprocessing canonicalization.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "ext/sanpier__casmi-spectrum-model-v1"
OUT = ROOT / "analysis/outside"
RDLogger.DisableLog("rdApp.*")


def load_model():
    pkg = types.ModuleType("_r1_neural")
    pkg.__path__ = [str(BUNDLE)]
    sys.modules["_r1_neural"] = pkg
    for name in ("features", "model"):
        spec = importlib.util.spec_from_file_location("_r1_neural." + name, BUNDLE / (name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    feat = sys.modules["_r1_neural.features"]
    cfg = json.loads((BUNDLE / "config.json").read_text())
    net = sys.modules["_r1_neural.model"].SpectrumCandidateModel(cfg)
    ckpt = torch.load(BUNDLE / "best_validation_model.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["state_dict"])
    return feat, cfg, net.eval()


def load_rows() -> pd.DataFrame:
    parts = []
    for fair in range(3):
        d = pd.read_parquet(ROOT / f"work/out_v69-fair{fair}/rank_rows.parquet")
        d["fair"] = fair
        parts.append(d)
    d = pd.concat(parts, ignore_index=True).sort_values(["mid", "final_rank"], kind="stable")
    d = d.groupby("mid", sort=False, group_keys=False).head(5).copy()
    assert len(d) == 1170 and d.mid.nunique() == 234
    return d


def load_spectra(mids: set[str]) -> dict[str, list[dict]]:
    q = pd.concat([pd.read_parquet(OUT / "rebuilt_queries" / f"sim{k}_test.parquet") for k in range(6)], ignore_index=True)
    q = q[q.molecule_id.isin(mids)]
    out = {}
    for mid, g in q.groupby("molecule_id", sort=False):
        rows = []
        for r in g.itertuples(index=False):
            ce = np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [], dtype=float).ravel()
            ce = ce[np.isfinite(ce)]
            try:
                pk, n = feat.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, cfg["max_peaks"])
                if n < cfg["min_peaks"]:
                    continue
                mt, ad = feat.metadata(r.precursor_mz, r.adduct, r.ionization_mode, ce)
                rows.append((pk, n, mt, ad))
            except (ValueError, TypeError):
                continue
        out[str(mid)] = rows
    return out


def tautomers(smiles: str, limit: int = 5) -> list[str]:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return []
    vals = []
    for tm in rdMolStandardize.TautomerEnumerator().Enumerate(mol):
        s = Chem.MolToSmiles(tm, canonical=True)
        if s not in vals:
            vals.append(s)
        if len(vals) >= limit:
            break
    return vals or [Chem.MolToSmiles(mol, canonical=True)]


@torch.inference_mode()
def score_variants(smiles_list: list[str], spectra: list[dict]) -> np.ndarray:
    fps = []
    for s in smiles_list:
        fps.append(feat.structure(s, cfg["fp_bits"])[-1])
    F = torch.tensor(np.stack(fps), dtype=torch.float32)
    M = net.encode_molecules(F)
    Z = torch.tensor(np.stack([x[0] for x in spectra]), dtype=torch.float32)
    P = torch.tensor(np.stack([x[2] for x in spectra]), dtype=torch.float32)
    A = torch.tensor([x[3] for x in spectra], dtype=torch.long)
    L = torch.tensor([x[1] for x in spectra], dtype=torch.long)
    SZ, SP = net.encode_spectra(Z, L, P, A)
    cos = SZ @ M.T
    fp = SP @ F.T / cfg["fp_bits"]
    return (cos / cfg["temperature"] + cfg["fp_score_weight"] * fp).mean(0).numpy()


def main():
    global feat, cfg, net
    feat, cfg, net = load_model()
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 2)))
    rows = load_rows()
    spectra = load_spectra(set(rows.mid))
    records = []
    by_mid = {}
    for mid, g in rows.groupby("mid", sort=False):
        g = g.reset_index(drop=True)
        variants = []
        for i, r in g.iterrows():
            ts = tautomers(r.smiles, 5)
            variants.extend([str(r.smiles)] + ts)
        scores = score_variants(variants, spectra[mid])
        at = 0
        cand = []
        for i, r in g.iterrows():
            ts = tautomers(r.smiles, 5)
            ss = scores[at:at + len(ts) + 1]
            at += len(ts) + 1
            cand.append((float(ss[0]), float(np.max(ss)), float(np.min(ss)), len(ts), float(np.ptp(ss))))
            records.append({"mid": mid, "fair": int(r.fair), "final_rank": int(r.final_rank),
                            "is_truth": int(r.is_truth), "n_tautomers": len(ts),
                            "score_original": float(ss[0]), "score_max": float(np.max(ss)),
                            "score_min": float(np.min(ss)), "score_range": float(np.ptp(ss))})
        by_mid[mid] = cand
    out = pd.DataFrame(records)
    out.to_parquet(OUT / "codex7_scores.parquet", index=False)
    ranges = out.score_range.to_numpy(float)
    gaps, rank1_rank2 = [], []
    for mid, g in rows.groupby("mid", sort=False):
        vals = by_mid[mid]
        orig = np.array([x[0] for x in vals])
        order = np.argsort(-orig, kind="stable")
        if len(order) >= 2:
            gaps.append(float(orig[order[0]] - orig[order[1]]))
            rank1_rank2.append((float(np.max([x[1] for x in vals])), float(np.max([x[1] for x in vals[order[1:2][0]]])) if False else 0.0))
    # The comparison requested is score spread within a candidate versus the
    # original scorer's rank-1/rank-2 gap, both on the same 234 molecule set.
    result = {
        "scorer": "sanpier/casmi-spectrum-model-v1 best_validation_model.pt; local CPU",
        "n_molecules": int(rows.mid.nunique()), "n_candidates": int(len(rows)),
        "tautomer_limit": 5, "n_tautomers_total": int(out.n_tautomers.sum()),
        "candidate_range_max": float(ranges.max()), "candidate_range_mean": float(ranges.mean()),
        "candidate_range_median": float(np.median(ranges)),
        "candidate_range_nonzero": int(np.sum(ranges > 1e-12)),
        "rank1_rank2_gap_mean": float(np.mean(gaps)), "rank1_rank2_gap_median": float(np.median(gaps)),
        "rank1_rank2_gap_min": float(np.min(gaps)), "rank1_rank2_gap_max": float(np.max(gaps)),
        "max_range_over_gap": float(ranges.max() / max(np.min(gaps), 1e-12)),
        "all_exactly_invariant": bool(np.all(ranges <= 1e-12)),
    }
    (OUT / "codex7_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
