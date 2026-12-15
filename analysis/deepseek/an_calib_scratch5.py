"""SCRATCH 5 (an_calib): eyeball the s13tan fired rows (real stats, t=0.4)."""
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.load(open(W / "an_calib_b.json", encoding="utf-8"))
by_key = {str(r["key"]): r for r in d["rows"]}
px = {r["key"]: r for r in json.load(open(W / "an_calib_proxy.json", encoding="utf-8"))["rows"]}

fired = []
for r in d["rows"]:
    if r["status"] != "ok":
        continue
    t = r["tan12"] or 0
    if t < 0.4 or (r.get("tan1t") and False):
        pass
    if t < 0.4:
        continue
    if (r.get("tan1t") or 0) >= 0.4 and (r["tan12"] or 0) >= 0.4:
        # need tan13: compute quickly from smiles
        pass
print("recomputing tan13 per row (reuse eval dump):")
import hashlib
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_FP = {}


def fpof(s):
    if s not in _FP:
        m = Chem.MolFromSmiles(str(s))
        _FP[s] = None if m is None else (Chem.RemoveStereochemistry(m) or GEN.GetFingerprint(m))
    return _FP[s]


for r in d["rows"]:
    if r["status"] != "ok":
        continue
    smis = r["smiles25"]
    t13 = None
    if len(smis) > 2 and fpof(smis[0]) is not None and fpof(smis[2]) is not None:
        t13 = DataStructs.TanimotoSimilarity(fpof(smis[0]), fpof(smis[2]))
    # neighbour condition (real): any wrong nbr tan1t >= 0.4
    nw, mx = 0, 0.0
    for b, c in r.get("edges", []):
        o = by_key.get(b)
        if o is not None and o.get("truth_id") and int(o["truth_rank"]) != 1 and o.get("tan1t"):
            nw += 1
            mx = max(mx, float(o["tan1t"]))
    if (r["tan12"] or 0) >= 0.4 and (t13 or 0) >= 0.4 and nw >= 1 and mx >= 0.4:
        fired.append(dict(key=r["key"], truth=r["truth_rank"], tan12=round(r["tan12"], 3),
                          tan13=round(t13, 3), nbr_wrong=nw, nbr_t1t_max=round(mx, 3),
                          half=("fit" if int(hashlib.md5(r["key"].encode()).hexdigest(), 16) % 2 == 0 else "test"),
                          px=px.get(r["key"], {}).get("p_r1_ok")))
for f in sorted(fired, key=lambda x: x["truth"]):
    print(f)
print("\nfired", len(fired), "| truth@1 (loss):", sum(1 for f in fired if f["truth"] == 1),
      "| truth@3 (win):", sum(1 for f in fired if f["truth"] == 3),
      "| fit/test:", sum(1 for f in fired if f["half"] == "fit"), "/",
      sum(1 for f in fired if f["half"] == "test"))
