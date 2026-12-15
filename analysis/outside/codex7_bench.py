"""Evaluate max-over-RDKit-tautomers for the clean neural rank-1 bench."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "ext/sanpier__casmi-spectrum-model-v1"
R1 = ROOT / "work/r1bench"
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


def tautomers(smiles: str, limit: int = 5) -> list[str]:
    m = Chem.MolFromSmiles(str(smiles))
    if m is None:
        return []
    out = []
    enum = rdMolStandardize.TautomerEnumerator()
    enum.SetMaxTautomers(limit)
    for tm in enum.Enumerate(m):
        s = Chem.MolToSmiles(tm, canonical=True)
        if s not in out:
            out.append(s)
        if len(out) >= limit:
            break
    return out or [Chem.MolToSmiles(m, canonical=True)]


@torch.inference_mode()
def max_scores(m, cands, base_sc, feat, cfg, net):
    rec = []
    for s in m["spectra"]:
        try:
            pk, n = feat.peaks(s["mz"], s["it"], s["prec"], cfg["max_peaks"])
            if n < cfg["min_peaks"]:
                continue
            mt, ad = feat.metadata(s["prec"], s["adduct"], s["mode"], s.get("ce_ev", []))
            rec.append((pk, n, mt, ad))
        except (ValueError, TypeError):
            pass
    if not rec:
        return np.full(len(cands), np.nan)
    inputs, groups, variable = [], [], []
    for j, c in enumerate(cands):
        ts = tautomers(c["smiles"], 5)
        forms = [c["smiles"]] + ts
        fp0 = feat.structure(forms[0], cfg["fp_bits"])[-1]
        fps = [fp0] + [feat.structure(s, cfg["fp_bits"])[-1] for s in ts]
        if all(np.array_equal(fp0, fp) for fp in fps[1:]):
            continue
        variable.append(j)
        groups.append((len(inputs), len(forms)))
        inputs.extend(forms)
    result = np.asarray(base_sc, dtype=float).copy()
    if not variable:
        return result
    fps = [feat.structure(s, cfg["fp_bits"])[-1] for s in inputs]
    F = torch.tensor(np.stack(fps), dtype=torch.float32)
    M = net.encode_molecules(F)
    Z = torch.tensor(np.stack([x[0] for x in rec]), dtype=torch.float32)
    L = torch.tensor([x[1] for x in rec], dtype=torch.long)
    P = torch.tensor(np.stack([x[2] for x in rec]), dtype=torch.float32)
    A = torch.tensor([x[3] for x in rec], dtype=torch.long)
    SZ, SP = net.encode_spectra(Z, L, P, A)
    vals = (SZ @ M.T / cfg["temperature"] + cfg["fp_score_weight"] * (SP @ F.T / cfg["fp_bits"])).mean(0).numpy()
    for j, (a, n) in zip(variable, groups):
        result[j] = np.max(vals[a:a + n])
    return result


def tie_rr(scores, truth):
    if truth < 0:
        return 0.0
    s = np.asarray(scores, float); v = s[truth]
    hi = int(np.sum(s > v + 1e-12)); eq = int(np.sum(np.isclose(s, v, atol=1e-12, rtol=0)))
    if hi >= len(s): return 0.0
    return float(np.mean([1.0 / r for r in range(hi + 1, hi + eq + 1)]))


def main():
    feat, cfg, net = load_model()
    torch.set_num_threads(min(8, max(1, os.cpu_count() or 2)))
    bench = json.loads((R1 / "bench_npc.json").read_text())
    original = json.loads((R1 / "scores_neural_best_validation_model_npc.json").read_text())
    out, recs = {}, []
    for i, m in enumerate(bench):
        cands = [c for c in m["cands"] if c["key"] in original.get(m["mid"], {})]
        base = original[m["mid"]]
        keys = [c["key"] for c in cands]
        base_sc = np.asarray([base[k][2] for k in keys], float)
        mx = max_scores(m, cands, base_sc, feat, cfg, net)
        out[m["mid"]] = {c["key"]: float(v) for c, v in zip(cands, mx)}
        for name in ("sc", "cos", "fp"):
            vals = np.asarray([base[k][{"sc": 2, "cos": 0, "fp": 1}[name]] for k in keys], float)
            recs.append((name, vals, np.asarray([int(c["truth"]) for c in cands])))
        recs.append(("max_tautomer_sc", mx, np.asarray([int(c["truth"]) for c in cands])))
        if (i + 1) % 100 == 0:
            print(i + 1, "/", len(bench), flush=True)
    (ROOT / "analysis/outside/codex7_bench_npc_scores.json").write_text(json.dumps(out), encoding="utf-8")
    summary = {}
    for name in ("sc", "max_tautomer_sc", "cos", "fp"):
        vals = [(s, y) for n, s, y in recs if n == name]
        rr = [tie_rr(s, int(np.flatnonzero(y == 1)[0]) if np.any(y == 1) else -1) for s, y in vals]
        top = [bool(np.argmax(s) < len(y) and y[np.argmax(s)] == 1) for s, y in vals]
        summary[name] = {"n": len(vals), "mrr": float(np.mean(rr)), "top1": float(np.mean(top))}
    result = {"scorer": "sanpier/casmi-spectrum-model-v1 best_validation_model.pt; local CPU",
              "bench": "work/r1bench/bench_npc.json", "n_molecules": len(bench), "summary": summary}
    (ROOT / "analysis/outside/codex7_bench_npc_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
