import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\formulainj\_frozen\cells")
from f47 import canonicalize_smiles_to_ik14

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for k in range(6):
    st = pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv")
    ok = st.smiles.map(canonicalize_smiles_to_ik14)
    print(k, len(st), "parse", ok.notna().sum(), "raw==metric", int((ok == st.ik).sum()))
    bad = st[ok.isna()]
    if len(bad):
        print(bad[["mid", "ik", "smiles"]].head().to_string())
