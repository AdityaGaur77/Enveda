### New 2/3: which molecules are weak
`_weak_group()` rebuilds ishankarnick's 'restpos' stratum from files the pipeline has already written:
- best library cosine below 0.825 (`frozen_candidate_evidence.parquet`),
- the external-library stage left rank 1 alone (`submission_pre_apex_extlib.csv` vs `submission_pre_uniq.csv`),
- positive-mode spectra only (`test.parquet`).

This cell only defines the function.
