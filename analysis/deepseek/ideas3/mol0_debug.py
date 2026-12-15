import json, pickle, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
D = f"{ROOT}/work/r1bench"
cache = pickle.load(open(f"{ROOT}/analysis/deepseek/ideas3/frag_cache.pkl", "rb"))
b = json.load(open(f"{D}/bench_npc.json"))
m = b[0]
smi = m["cands"][0]["smiles"]
p = cache[smi]
sp = m["spectra"][0]
mz = np.array(sp["mz"]); it = np.array(sp["it"])
print("prec", sp["prec"], "adduct", sp["adduct"], "npeaks", len(mz))
print("pred piece masses (neutral):", np.round(p, 2).tolist())
for x in p:
    ion = x + 1.007276
    j = np.argmin(np.abs(mz - ion))
    print(f"  {x:8.3f} -> ion {ion:8.3f}  nearest peak {mz[j]:8.3f}  diff {ion-mz[j]:+7.3f}  rel {1e6*(ion-mz[j])/mz[j]:+7.1f} ppm")
print("top observed peaks:", [(round(a,3), round(bb,3)) for a,bb in sorted(zip(mz,it), key=lambda t:-t[1])[:12]])
print("M", m["mass"], "M+H", m["mass"]+1.007276)
