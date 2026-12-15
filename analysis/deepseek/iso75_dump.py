import pandas as pd, numpy as np
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda"); W = R/"analysis/deepseek/work"
d = pd.read_parquet(W/"iso75_pairs.parquet")
cols = ["mid","ship","t_formula","formula_equal","formula_delta_truth_to_impostor","tan_morgan","tan_maccs",
        "mcs_atoms","mcs_frac","d_rings","same_ring_sizes","n_pyranose_t","n_pyranose_i","n_furanose_t","n_furanose_i",
        "n_anomeric_t","n_anomeric_i","n_OH_t","n_OH_i","n_OMe_t","n_OMe_i","n_C=O_t","n_C=O_i","n_COOH_t","n_COOH_i",
        "n_glycosidicO_t","n_glycosidicO_i","n_aromatic_t","n_aromatic_i","np_score_t","np_score_i","t_pop","i_pop"]
pd.set_option("display.width",250); pd.set_option("display.max_columns",100)
print(d[cols].to_string())
print("\npop coverage truth", d.t_pop.notna().sum(), "impostor", d.i_pop.notna().sum())
print("d_pop quantiles", d.d_pop.describe().round(2).to_dict())
