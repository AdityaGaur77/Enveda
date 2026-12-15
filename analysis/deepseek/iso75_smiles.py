import pandas as pd
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda"); W = R/"analysis/deepseek/work"
d = pd.read_parquet(W/"iso75_pairs.parquet")
lines=[]
def g(r,k): return r.get(k)
for _, r in d.iterrows():
    lines.append(f"[{r['mid']}] ship={r['ship']} formula={r['t_formula']} sameF={r['formula_equal']} delta={r['formula_delta_truth_to_impostor']} "
                 f"T={r['tan_morgan']:.2f} MCS={r['mcs_atoms']}/{r['mcs_frac']:.2f} dRing={r['d_rings']} ringeq={r['same_ring_sizes']} "
                 f"pyr {r['n_pyranose_t']}/{r['n_pyranose_i']} fur {r['n_furanose_t']}/{r['n_furanose_i']} anom {r['n_anomeric_t']}/{r['n_anomeric_i']} "
                 f"OH {r['n_OH_t']}/{r['n_OH_i']} OMe {r['n_OMe_t']}/{r['n_OMe_i']} C=O {r['n_C=O_t']}/{r['n_C=O_i']} COOH {r['n_COOH_t']}/{r['n_COOH_i']} "
                 f"glyc {r['n_glycosidicO_t']}/{r['n_glycosidicO_i']} arom {r['n_aromatic_t']}/{r['n_aromatic_i']} "
                 f"np {r['np_score_t']:.1f}/{r['np_score_i']:.1f} pop {r['t_pop']}/{r['i_pop']}")
    lines.append(f"   TRUTH {r['t_smiles']}")
    lines.append(f"   IMPOS {r['i_smiles']}")
open(W/"iso75_smiles.txt","w",encoding="utf-8").write("\n".join(lines))
print("wrote", len(lines), "lines")
