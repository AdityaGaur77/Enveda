import json
import os
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
cands = [
    ("sanpier", ROOT / "ext/sanpier__casmi-spectrum-model-v1"),
    ("v80 ours_bundle", ROOT / "analysis/probes/work/run_pool_rerun_e004/ours_bundle"),
    ("nn2 s1", ROOT / "work/nn2/s1/casmi_spectrum_model_ours_v2"),
    ("nn2 s2", ROOT / "work/nn2/s2/casmi_spectrum_model_ours_v2"),
    ("nn2 s3", ROOT / "work/nn2/s3/casmi_spectrum_model_ours_v2"),
    ("nn2 s4", ROOT / "work/nn2/s4/casmi_spectrum_model_ours_v2"),
    ("fpnet v3", ROOT / "ext/ahmedberatozer__casmi26-v3-models"),
    ("fpnet v4b fold0", ROOT / "ext/ahmedberatozer__casmi26-v4b-models"),
    ("fpnet full1", ROOT / "ext/ahmedberatozer__casmi26-fpnet-full1"),
    ("v2-pool bits", ROOT / "ext/ahmedberatozer__casmi26-v2-pool"),
]
for name, p in cands:
    if not p.is_dir():
        print(f"{name:16s} MISSING {p}")
        continue
    files = sorted(f.name for f in p.iterdir() if f.is_file())
    print(f"{name:16s} {p.name}/ :: {files}")
    for cfg_name in ("config.json", "config_used.json"):
        cp = p / cfg_name
        if cp.is_file():
            try:
                cfg = json.loads(cp.read_text())
                keys = {k: cfg[k] for k in cfg if any(t in k.lower() for t in
                        ("fp", "temperature", "score_weight", "max_peaks", "d_model", "layers", "bits"))}
                print(f"    {cfg_name}: {json.dumps(keys)[:400]}")
            except Exception as e:
                print(f"    {cfg_name}: parse error {e}")
