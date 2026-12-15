import pandas as pd, numpy as np
from rdkit import Chem

# 1. Check v69-fair MSG overlap (is gl_2 > gl_1 & vr2 < vr1 clean on MSG-free truths?)
msg = pd.read_csv("ext/massspecgym/MassSpecGym.tsv", sep="\t", usecols=["inchikey", "fold"])
msg_train = set(msg[msg.fold == "train"].inchikey.str[:14])
msg_all = set(msg.inchikey.str[:14])

rfs = [pd.read_parquet(f"work/out_v69-fair{s}/rank_rows.parquet") for s in [0,1,2]]
rf = pd.concat(rfs, ignore_index=True)
tr_keys = rf[rf.is_truth == 1][["mid", "key"]].drop_duplicates()
tr_keys["in_msg_train"] = tr_keys.key.isin(msg_train)
tr_keys["in_msg_all"] = tr_keys.key.isin(msg_all)
print("=== v69-fair truth overlap with MassSpecGym ===")
print("total:", len(tr_keys), "in_msg_train:", tr_keys.in_msg_train.sum(), "in_msg_all:", tr_keys.in_msg_all.sum())

r1 = rf[rf.final_rank == 1].set_index("mid")
r2 = rf[rf.final_rank == 2].set_index("mid")
pairs = r1.join(r2, lsuffix="_1", rsuffix="_2").join(tr_keys.set_index("mid"))
clean_pairs = pairs[~pairs.in_msg_train]
print(f"MSG-train-FREE v69-fair pairs: {len(clean_pairs)}")
for name, c in [
    ("gl_2 - gl_1 > 0.05", (clean_pairs.gl_2 - clean_pairs.gl_1) > 0.05),
    ("gl_2 > gl_1 & v_rank_2 < v_rank_1", (clean_pairs.gl_2 > clean_pairs.gl_1) & (clean_pairs.v_rank_2 < clean_pairs.v_rank_1)),
    ("gl_2 - gl_1 > 0.03 & v_rank_2 < v_rank_1", ((clean_pairs.gl_2 - clean_pairs.gl_1) > 0.03) & (clean_pairs.v_rank_2 < clean_pairs.v_rank_1)),
    ("v_rank_2 == 1 & gl_2 > gl_1", (clean_pairs.v_rank_2 == 1) & (clean_pairs.gl_2 > clean_pairs.gl_1)),
]:
    sub = clean_pairs[c]
    w, l = int(sub.is_truth_2.sum()), int(sub.is_truth_1.sum())
    print(f"  [MSG-free {name:38s}] fired={len(sub):2d}, W={w:2d}, L={l:2d}, dMRR={(w-l)*0.5/len(clean_pairs):+.4f}")

# 2. Check base_peak_intensity CE decay ratio in train.parquet (timsTOF)
tr = pd.read_parquet("data/train.parquet", columns=["ingest_lib", "inchikey14", "molecular_formula", "normalized_smiles", "adduct", "collision_energy_ev", "base_peak_intensity"])
tims = tr[(tr.ingest_lib == "enveda-180") & (tr.adduct == "[M+H]+")].copy()
tims["ce"] = tims.collision_energy_ev.apply(lambda x: ",".join(str(int(v)) for v in x) if x is not None else "")
tims = tims[tims.ce.isin(["20", "40", "60"])]
piv = tims.pivot_table(index=["inchikey14", "molecular_formula", "normalized_smiles"], columns="ce", values="base_peak_intensity", aggfunc="median").dropna(subset=["20", "60"])
piv["r60_20"] = np.log10((piv["60"] + 1) / (piv["20"] + 1))
piv = piv.reset_index()
print(f"\n=== timsTOF enveda-180 BPI(60)/BPI(20) pairs: {len(piv)} ===")
# Check variance within same-formula isomers vs across formulas
iso_fms = piv.molecular_formula.value_counts()
multi_fms = iso_fms[iso_fms >= 5].index
sub_iso = piv[piv.molecular_formula.isin(multi_fms)]
print(f"Isomer groups with >=5 mols: {len(multi_fms)}, mols={len(sub_iso)}, std of log10(bpi60/bpi20) within formula: {sub_iso.groupby('molecular_formula').r60_20.std().median():.3f}, overall std: {sub_iso.r60_20.std():.3f}")

# 3. Check test.parquet [M+H]+ mass-delta pairs: do they share MS2 modified cosine?
t = pd.read_parquet("data/test.parquet")
tp = t[t.adduct == "[M+H]+"].copy()
# Merge peaks per molecule_id (simple 0.01 Da bin cosine & mod-cosine)
def make_spec(g):
    mzs, its = [], []
    for m_arr, i_arr in zip(g.ms2_mzs, g.ms2_normalized_intensities):
        mzs.extend(m_arr); its.extend(i_arr)
    prec = float(g.precursor_mz.median())
    bins = {}
    for m, it in zip(mzs, its):
        if m < prec - 2.0:
            b = round(m, 2)
            bins[b] = bins.get(b, 0.0) + np.sqrt(max(0.0, it))
    norm = np.sqrt(sum(v*v for v in bins.values())) or 1.0
    return prec, {k: v/norm for k, v in bins.items()}

specs = {mid: make_spec(g) for mid, g in tp.groupby("molecule_id")}
mids = list(specs.keys())
for dname, delta in [("H2O 18.0106", 18.01056), ("CH2 14.0157", 14.01565), ("O 15.9949", 15.99491), ("Ac 42.0106", 42.01056)]:
    hits = []
    for i in range(len(mids)):
        p1, s1 = specs[mids[i]]
        for j in range(len(mids)):
            if i == j: continue
            p2, s2 = specs[mids[j]]
            if abs((p2 - p1) - delta) < 0.005:
                # direct cosine + shifted cosine
                dcos = sum(s1[k]*s2[k] for k in s1 if k in s2)
                shift = round(delta, 2)
                scos = sum(s1[k]*s2.get(round(k+shift, 2), 0.0) for k in s1)
                hits.append((dcos, scos, mids[i], mids[j]))
    hits.sort(key=lambda x: -(x[0]+x[1]))
    hi = sum(1 for d, s, _, _ in hits if d >= 0.4 or s >= 0.4 or (d+s) >= 0.5)
    print(f"test.parquet [M+H]+ {dname}: {len(hits)} pairs within 5mDa, {hi} with cos/scos >= 0.4; top3: {[(round(d,2), round(s,2)) for d,s,_,_ in hits[:3]]}")
