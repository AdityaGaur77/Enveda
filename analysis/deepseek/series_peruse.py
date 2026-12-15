import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
R = pd.read_csv(W / "series_measure_per_node.csv")
cols = ["mid", "n_keys", "kept", "deg", "nb_n", "rank_base", "rank_in_murcko", "n_murcko",
        "rank_in_generic", "n_generic", "nbr_top1_murcko_hits", "nbr_top1_generic_hits",
        "self_m", "self_g", "nbt_m", "nbt_g", "tan_oracle_nbr", "boost_m_1.0"]
print(R[cols].to_string(index=False))
print()
print("nodes with nb_n>0:", int((R.nb_n > 0).sum()), "of", len(R))
print("murcko group size distribution:", R.n_murcko.value_counts().sort_index().to_dict())
print("generic group size distribution:", R.n_generic.value_counts().sort_index().to_dict())
print("rank_in_murcko:", R.rank_in_murcko.value_counts().sort_index().head(10).to_dict())
print("truth scaffold empty rows:", int(R.truth_scaffold.isna().sum()))
