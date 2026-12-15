"""Identity-risk probe on the structures that enter lists: pool rows, analogue neighbours, merged lists.

Reports how often the old tautomer-first score_key differs from the official f47 identity, and how often
each stored key in the files differs. Also counts stereo markers, so the reader can see the audit's power.
"""
import importlib.util
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

spec = importlib.util.spec_from_file_location("chem_v4b", ROOT / "ext/ahmedberatozer__casmi26-v4b-models/code/casmi/chem.py")
chem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chem)


@lru_cache(maxsize=400000)
def off(s):
    return canonicalize_smiles_to_ik14(s)


@lru_cache(maxsize=400000)
def old(s):
    return chem.score_key(s)


def audit(smiles, label, stored=None):
    smis = list(dict.fromkeys(smiles))
    o = [off(s) for s in smis]
    c = [old(s) for s in smis]
    mism = [(s, a, b) for s, a, b in zip(smis, o, c) if a != b]
    stereo = sum("@" in s for s in smis)
    stored_mism = None
    if stored is not None:
        stored_mism = sum(str(k) != str(a) for k, a in zip(stored, o))
    return dict(label=label, n_unique_smiles=len(smis), n_with_stereo_marker=stereo,
                n_official_vs_score_key_mismatch=len(mism), n_stored_vs_official_mismatch=stored_mism,
                examples=mism[:8])


out = []
rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet") for k in range(3)],
               ignore_index=True)
out.append(audit(rk.smiles.astype(str).tolist(), "v66_sim_rank_rows", rk.key.astype(str).tolist()))

for name in ("analog_var_neighbors_2ad.parquet", "an_cold_enveda_neighbors.parquet"):
    d = pd.read_parquet(W / name)
    out.append(audit(d.smiles.astype(str).tolist(), name,
                     d.libkey.astype(str).tolist() if "libkey" in d.columns else None))
    print(name, d.shape, d.columns.tolist(), flush=True)

hedge = json.loads((W / "an_hedge_b_warm.json").read_text(encoding="utf-8"))
ms = [s for r in hedge["rows"] if r.get("status") == "ok" for s in r["merged25"]]
out.append(audit(ms, "an_hedge_b_warm_merged25"))

print(json.dumps(out, indent=1))
(W / "an_key_identity_risk.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
