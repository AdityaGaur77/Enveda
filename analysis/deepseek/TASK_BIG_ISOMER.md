# Big idea job B: same-formula isomers at rank 1 (95.6% of rank-1 errors)
Read `analysis/deepseek/TASK_BIG_COMMON.md` first.
Neural re-rankers lost on the leaderboard. Look for NON-neural or physics-based evidence that separates isomers
and that the pipeline does not use yet: e.g. multiple spectra per molecule (collision energies, adducts, both
modes) used jointly; fragment formula annotation coverage (how many peaks a candidate explains with valid
sub-formulas); neutral-loss patterns; ion mobility / CCS if the data has it (check columns of data/test.parquet
and data/train.parquet); retention-like properties; consistency with the train set's same-lab chemistry.
First check the columns that the hidden test has and that we do not use. Write `analysis/deepseek/big_isomer.md`.
