import json, re, base64, lzma, os
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

# 1. Inspect work/frigid/eval_tims_np.json & gen_tims_np_ft.jsonl
for p in ["work/frigid/eval_tims.json", "work/frigid/eval_tims_np.json", "work/frigid/fpcompare.json"]:
    if os.path.exists(p):
        print(f"=== {p} ===")
        print(open(p).read()[:1000])

import pandas as pd
if os.path.exists("work/frigid/gen_tims_np_ft.jsonl"):
    tr = pd.read_parquet("data/train.parquet", columns=["ingest_lib", "inchikey14", "normalized_smiles", "molecular_formula"])
    tr_np = tr[tr.ingest_lib == "enveda-np-examples"].drop_duplicates("inchikey14").set_index("inchikey14")
    rows = [json.loads(l) for l in open("work/frigid/gen_tims_np_ft.jsonl", encoding="utf-8")]
    print(f"\n=== gen_tims_np_ft.jsonl ({len(rows)} mols) ===")
    ranks, scaf_hits, best_tan = [], 0, []
    for r in rows:
        k = r["ik14"]
        tsmi = tr_np.loc[k, "normalized_smiles"]
        tmol = Chem.MolFromSmiles(tsmi)
        tfp = AllChem.GetMorganFingerprintAsBitVect(tmol, 2, nBits=2048)
        tscaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(tmol))
        preds = r["preds"]
        pkeys = [Chem.MolToInchiKey(Chem.MolFromSmiles(p[0]))[:14] for p in preds if Chem.MolFromSmiles(p[0])]
        rk = pkeys.index(k) + 1 if k in pkeys else 99
        ranks.append(rk)
        scafs = {Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(p[0]))) for p in preds[:25] if Chem.MolFromSmiles(p[0])}
        if tscaf in scafs: scaf_hits += 1
        tans = [DataStructs.TanimotoSimilarity(tfp, AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(p[0]), 2, nBits=2048)) for p in preds[:25] if Chem.MolFromSmiles(p[0])]
        best_tan.append(max(tans) if tans else 0.0)
    import numpy as np
    ranks = np.array(ranks)
    print(f"  top1={(ranks==1).sum()}/{len(ranks)}, top5={(ranks<=5).sum()}, top10={(ranks<=10).sum()}, top25={(ranks<=25).sum()}, scaf_in_top25={scaf_hits}/{len(ranks)}, median_best_tan_in_25={np.median(best_tan):.3f}")

# 2. Inspect FROZEN_B64 inside p524 cell 7: which models/datasets does it use?
nb = json.load(open("kaggle/p524/casmi26-p524.ipynb", encoding="utf-8"))
s7 = "".join(nb["cells"][7]["source"])
c7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", s7).group(1))).decode("utf-8", errors="replace")
m_fb = re.search(r"FROZEN_B64\s*=\s*['\"]([^'\"]+)['\"]", c7)
if m_fb:
    fnb = json.loads(lzma.decompress(base64.b64decode(m_fb.group(1))).decode("utf-8"))
    print(f"\n=== FROZEN_B64 ({len(fnb['cells'])} cells) ===")
    for i, c in enumerate(fnb["cells"]):
        if c["cell_type"] != "code": continue
        src = "".join(c["source"])
        if any(w in src for w in ["fpnet", "ranker", "dreams", "v4b", "v3", "prvsiyan", "Engine"]):
            hits = [l.strip()[:100] for l in src.splitlines() if any(w in l for w in ["fpnet", "ranker", "dreams", "v4b", "v3", "prvsiyan", "slug", "DATASET"])]
            if hits:
                print(f"  fcell {i:2d}: {hits[:4]}")

# 3. Check VT cell 34 runner: does it write vt_lists.json for all 400 molecules regardless of strat?
s34 = "".join(nb["cells"][34]["source"])
dec34 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", s34).group(1))).decode("utf-8", errors="replace")
for l in dec34.splitlines():
    if any(k in l for k in ["vt_lists.json", "runner", "strat", "notrestpos"]):
        print("VT:", l[:120])
