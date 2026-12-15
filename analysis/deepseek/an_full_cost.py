"""Marginal cost of the tier neural stage as a function of the number of scored rows.

The analog cell already parses + fingerprints every row of the +/-10 ppm window (an_time.md: 95 % of
its 6.03 s/task). This measures only what a neural stage would add on top: encode_spectra once and
encode_molecules + score over N rows, single torch thread, i.e. one of the four forked workers.

Run: py -3.14 -X utf8 analysis/deepseek/an_full_cost.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
BUNDLE = ROOT / "ext/sanpier__casmi-spectrum-model-v1"

import torch

sys.path.insert(0, str(BUNDLE))
from model import SpectrumCandidateModel

torch.set_num_threads(1)
cfg = json.loads((BUNDLE / "config.json").read_text())
model = SpectrumCandidateModel(cfg)
model.load_state_dict(torch.load(BUNDLE / "best_validation_model.pt", map_location="cpu", weights_only=True)["state_dict"])
model.eval()

print("cfg", {k: cfg[k] for k in ("fp_bits", "temperature", "fp_score_weight", "max_peaks") if k in cfg})
rng = np.random.default_rng(0)
zq = torch.zeros(1, int(cfg["embedding"]))
pq = torch.zeros(1, int(cfg["fp_bits"]))
rows = {}

for N in (10, 25, 50, 100, 250, 1000, 5000, 15103, 30000):
    fp_np = (rng.random((N, int(cfg["fp_bits"]))) < 0.05).astype(np.float32)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, N, 1024):
            b = torch.as_tensor(fp_np[start:start + 1024])
            s = (model.encode_molecules(b) @ zq.T).squeeze(1) / cfg["temperature"]
            s = s + cfg["fp_score_weight"] * (b @ pq.T).squeeze(1) / cfg["fp_bits"]
    dt = time.perf_counter() - t0
    rows[N] = dt
    print("N %6d  model %.4f s  (%.1f us/row)" % (N, dt, 1e6 * dt / N))

# spectrum encoding is a fixed per-task cost already inside the bench's t_model

out = ROOT / "analysis/deepseek/work/an_full_cost.json"
out.write_text(json.dumps(dict(fp_bits=int(cfg["fp_bits"]), model_s={str(k): v for k, v in rows.items()},
                              cfg={k: cfg[k] for k in cfg if isinstance(cfg[k], (int, float, str))}), indent=2))
print("saved", out)
