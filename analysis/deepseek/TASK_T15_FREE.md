# T15_FREE. Read BRIEF_1213.md first (all rules hold).
Job: "free points" audit of the FINAL submission.csv that kaggle/p531wcap writes. Use any saved wcap-like output under work/ (submission csv, dry-run csv) or rebuild a list offline.
Check: (1) duplicate InChIKey14 inside one list (stereo/tautomer twins waste slots; MRR@25 scores on IK14), (2) lists with fewer than 25 unique IK14, (3) SMILES that RDKit cannot parse or whose IK14 differs from the candidate-pool IK14,
(4) separator/format issues. For each, count lists affected and say whether a dedup/pad fix could move a truth into the top 25 or up. Price on r5 with the real code if possible.
Report: analysis/deepseek/t15_free.md
