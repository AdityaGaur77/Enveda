import sys
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")
import an_slots_gate as g
import pandas as pd

d = g.run_sim()
print("\nbase_rank==0 (truth outside the shipped 25):", int((d.base_rank == 0).sum()))
print("base_rank distribution:", {int(k): int(v) for k, v in d.base_rank.value_counts().sort_index().items()})
fix = d[(d.base_rank != 1) & (d.r_rank1_13579 == 1)]
print("\nrows the rank-1 rule 'fixes':")
print(fix[["key", "base_rank", "truth_rank", "truth_rank_new", "n_new", "top1_cos"]].to_string(index=False))
print("\nrows where the tier top-1 is the truth and the base rank-1 is not:")
sub = d[(d.truth_rank == 1) & (d.base_rank != 1)]
print(sub[["key", "base_rank", "truth_rank_new", "n_new", "top1_cos"]].head(20).to_string(index=False))
print("n =", len(sub), " of which base_rank==0:", int((sub.base_rank == 0).sum()))
