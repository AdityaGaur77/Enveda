Defaults rejected — NO-GO

The published diagnostic-ion idea clears the coverage gate but fails the real-pipeline test. The RDKit SMARTS library covers 39/75 audited same-formula pairs. On the clean `bench_npc` replication, the rules cover 113/297 rank-1 errors (297 errors among 655 molecules scored by neural + ftA GLACIER + popularity). Coverage is structural union over truth and current rank-1 impostor; it is not an oracle label.

I implemented CPU-only candidate-specific ion lists for flavonoid retro-Diels–Alder 1,3A+/1,3B+ reporters, ortho H2O/MeOH losses, caffeoyl/feruloyl-quinic 191/179/173 reporters, glucuronide/glucoside losses, O-glycoside Y0/Y0-H radical ions, and C/O-glycoside 0,2X/0,3X losses. Candidate hits are summed as sqrt(normalized intensity), then fused with `z(-final_rank)`; the weight is selected only on the md5 fit half, with tie-averaged RR and a test-half bootstrap CI.

Real v69 top-25: 5,826 candidates, 107 fit and 127 test molecules. Fit selected `w=0.15`. Base test MRR@25 was 0.64226; diagnostic fusion was 0.63275, Δ = −0.00951, bootstrap 95% CI [−0.02651, +0.00730]. There were 2 unique rank-1 wins and 2 losses. The CI is not above zero, so this is NO-GO.

Observed test-query rule hits and unique rank-1 wins: ortho-effect 44/2; flavonoid RDA 36/2; O-glycoside radical 13/0; glycoside neutral loss 11/0; glucuronide 3/0; O-glycoside cross-ring 3/0; C-glycoside cross-ring 2/0. The quinic-acyl class covered one audited pair structurally but produced no observed test hit. No Kaggle file or `HANDOFF.md` was edited.
