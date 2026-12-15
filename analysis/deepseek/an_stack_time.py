"""AN-STACKAUDIT: measure what each add-on costs inside the 5,400 s notebook budget.

pick5 : one `_pick5_score_pool` call = 25 candidate fingerprints + 2 encoder forwards, measured
        after the load, on real train SMILES, single thread (the cell's torch setting). The
        per-call breakdown (fingerprints / spectrum embeds / molecule embeds) is printed so the
        cost is attributable, and the median of several rounds is reported because this box is
        noisy.
hedge : one `_hedge_swap` call = MolFromSmiles + Morgan for the merged 25-answer list.

Also prints the an_full bench's own stage times (t_fp_mean / t_model_mean) for context.
"""
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
SANPIER = ROOT / "ext/sanpier__casmi-spectrum-model-v1"


def load_cell(name, tag):
    g = {"__name__": tag}
    src = (ROOT / "analysis/deepseek" / name).read_text(encoding="utf-8")
    exec(compile(src, name, "exec"), g)
    return g


g = load_cell("an_pick5_cell.py", "an_stack_time")
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
g["_AN_STATE"].update(Chem=Chem, gen=gen)

smis = pd.read_parquet(ROOT / "data/train.parquet",
                       columns=["normalized_smiles"]).normalized_smiles.dropna().astype(str)
pool, seen = [], set()
for s in smis.head(4000).tolist():
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        continue
    Chem.RemoveStereochemistry(m)
    c = Chem.MolToSmiles(m)
    if c in seen:
        continue
    seen.add(c)
    pool.append((float(len(pool)) / 100.0, s, c))
    if len(pool) == 25:
        break

sp = pd.read_parquet(ROOT / "work/msgpt/sim0_test.parquet").iloc[0]
rec = [dict(mzs=sp.ms2_mzs, intensities=sp.ms2_normalized_intensities,
            precursor_mz=sp.precursor_mz, adduct=sp.adduct,
            ionization_mode=sp.ionization_mode, collision_energy=sp.collision_energy_ev)]

g["BUNDLE"] = str(SANPIER)
t0 = time.monotonic()
ok = g["_pick5_load"]()
load_s = time.monotonic() - t0
torch, feat, cfg, model = g["_PICK5_W"]["torch"], g["_PICK5_W"]["feat"], g["_PICK5_W"]["cfg"], g["_PICK5_W"]["model"]
print("pick5 model load %.2f s ok=%s torch threads %d" % (load_s, ok, torch.get_num_threads()))

order = g["_pick5_score_pool"](pool, rec)
print("fused order valid:", order is not None and sorted(order) == sorted(pool))

# breakdown of one call
t = time.monotonic()
fps = [feat.structure(smi, cfg["fp_bits"])[-1] for _, smi, _ in pool]
t_fp = (time.monotonic() - t) * 1000
F = torch.as_tensor(np.stack(fps), dtype=torch.float32)

p, n = feat.peaks(rec[0]["mzs"], rec[0]["intensities"], rec[0]["precursor_mz"], cfg["max_peaks"])
m, a = feat.metadata(rec[0]["precursor_mz"], rec[0]["adduct"], rec[0]["ionization_mode"],
                     rec[0].get("collision_energy"))
with torch.inference_mode():
    t = time.monotonic()
    tt = [torch.as_tensor(np.array([x])) for x in (p, n, m, a)]
    zq, pq = model.encode_spectra(tt[0].float(), tt[1].long(), tt[2].float(), tt[3].long())
    t_spec = (time.monotonic() - t) * 1000
    t = time.monotonic()
    model.encode_molecules(F) @ zq.mean(0)
    t_mol = (time.monotonic() - t) * 1000
print("one call breakdown: fingerprints %.1f ms  spectrum %.1f ms  molecules %.1f ms"
      " (fp_bits %s max_peaks %s)" % (t_fp, t_spec, t_mol, cfg.get("fp_bits"), cfg.get("max_peaks")))

times = []
for _ in range(20):
    t = time.monotonic()
    g["_pick5_score_pool"](pool, rec)
    times.append((time.monotonic() - t) * 1000)
med = statistics.median(times)
print("pick5 pool-25 stage: median %.0f ms  p90 %.0f ms  max %.0f ms"
      % (med, sorted(times)[18], max(times)))

merged = [s for _, s, _ in pool]
gh = load_cell("an_hedge_cell.py", "an_stack_time_h")
gh["_AN_STATE"].update(Chem=Chem, gen=gen)
gh["_hedge_swap"](merged)
t0 = time.monotonic()
for _ in range(20):
    gh["_hedge_swap"](merged)
hedge_ms = (time.monotonic() - t0) / 20 * 1000
print("hedge swap on 25 answers: %.1f ms/task" % hedge_ms)

d = json.loads((W / "an_full_warm.json").read_text(encoding="utf-8"))
print("an_full warm stage means: t_fp %s s  t_model %s s" % (d.get("t_fp_mean"), d.get("t_model_mean")))

budget = 5400.0
n = 300
print("\nbudget 5400 s on %d tasks: pick5 %.0f s (%.1f%%), including %.0f s model load;"
      " hedge %.1f s (%.2f%%)"
      % (n, n * med / 1000, 100 * (n * med / 1000 + load_s) / budget, load_s,
         n * hedge_ms / 1000, 100 * n * hedge_ms / 1000 / budget))
