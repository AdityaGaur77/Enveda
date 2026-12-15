"""Offline, MSG-free coverage of the parent-spectrum (PS) evidence.

Uses only the competition data (data/train.parquet), the local copy of the candidate pool
(ext/ahmedberatozer__casmi26-v2-pool: pool_meta.parquet + train_structs.parquet) and the PS consensus
function shipped in the patch (vt_core.ps_consensus). No MassSpecGym data and no model outputs.

Run: py -3.14 -X utf8 analysis/deepseek/parent512_coverage.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
VC = ROOT / "analysis/deepseek/work/parent512/e365_vt_core.py"
OUT = ROOT / "analysis/deepseek/work/parent512/parent512_coverage.txt"

spec = importlib.util.spec_from_file_location("vt_core_ps", VC)
vc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vc)
print("PS_ADD", vc.PS_ADD, "PS_TOL", vc.PS_TOL, "PS_TOPK", vc.PS_TOPK)

pm = pd.read_parquet(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",
                     columns=["key", "pid", "mass", "train_sid"])
print("pool rows", len(pm), "with train_sid>=0", int((pm.train_sid >= 0).sum()), "distinct pids", pm.pid.nunique())

ts = pd.read_parquet(ROOT / "ext/ahmedberatozer__casmi26-v2-pool/train_structs.parquet",
                     columns=["sid", "inchikey14"]).set_index("sid").inchikey14

tr = pd.read_parquet(ROOT / "data/train.parquet",
                     columns=["inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
tr = tr[tr.adduct.isin(vc.PS_ADD)]
print("train rows in PS adducts", len(tr), "distinct keys", tr.inchikey14.nunique())

lib = {}
n_bad = 0
for (ik, ad), g in tr.groupby(["inchikey14", "adduct"], sort=False):
    rows = [(float(p), np.asarray(m, np.float64), np.asarray(i, np.float64))
            for p, m, i in zip(g.precursor_mz.values, g.ms2_mzs.values, g.ms2_normalized_intensities.values)]
    c = vc.ps_consensus(rows)
    if c is None:
        n_bad += 1
        continue
    lib[(ik, ad)] = c
print("library consensus spectra", len(lib), "groups that fail ps_consensus", n_bad)
n_peaks = np.array([len(c[1]) for c in lib.values()])
print("consensus peak counts: median", float(np.median(n_peaks)), "p10", float(np.percentile(n_peaks, 10)),
      "min", int(n_peaks.min()), ">=4 peaks", int((n_peaks >= 4).sum()))

# pool parents that could ever receive evidence: train_sid >= 0 and a library consensus
pm["inchikey14"] = [ts.get(int(s)) if s is not None and int(s) >= 0 else None for s in pm.train_sid.values]
pm = pm[pm.inchikey14.notna()]
keys = set(pm.inchikey14)
have = {k for (k, _) in lib}
print("pool structures with a train sid", len(pm), "distinct keys", len(keys),
      "keys with a library spectrum", len(keys & have), f"{100 * len(keys & have) / max(1, len(keys)):.1f}%")

# per-adduct view
for ad in vc.PS_ADD:
    n = len({k for (k, a) in lib if a == ad})
    print(f"  {ad:8s} consensus spectra for {n} distinct keys")

lines = [
    f"library consensus spectra: {len(lib)} (from {len(tr):,} competition-train spectra in [M+H]+/[M-H]-)",
    f"pool structures with train_sid>=0: {len(pm):,} of {len(pd.read_parquet(ROOT / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet', columns=['pid'])):,}",
    f"of those, with a usable parent spectrum: {len(keys & have):,} / {len(keys):,} keys = {100 * len(keys & have) / max(1, len(keys)):.1f}%",
    f"consensus peaks: median {float(np.median(n_peaks)):.0f}, >=4 peaks {int((n_peaks >= 4).sum()):,}/{len(n_peaks):,}",
]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
