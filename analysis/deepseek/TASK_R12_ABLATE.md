# TASK R12_ABLATE — rank the next stage ablations of the 0.531 base
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit.
Read SKILL_RULE.txt. Report analysis/deepseek/r12_ablate.md: a ranked table of the next 6 ablation probes.
Context: board probes are our only reliable judge (offline benches were wrong 3 times). Running now: p531xe (ENABLE_E180X False),
p531xn (ENABLE_NPX False). Base code: analysis/outside/p531s_decoded/ (cell_02.py = config flags; cell_37_dec0.py = e160 fusion;
cell_41.py = neural swap). Commit-run audits with per-stage change counts: work/runlogs/p531s/*.json. Public notebook version
tables in ref_notebooks/ show the LB history of stages.
For each late stage (P5 tail, FR3-25, APRIOR, UNIQ, NPX, NPF, E180X, D-L1, n1c-omni, VT overlay, analog NB12/AN2, STRAT, e160 ICE/GL,
dual-sync, apex-extlib, documentation prior, V8 mass): the exact flag/constant that turns it off (one line change), whether it can
change rank 1, its change counts in the 12-molecule commit run, the public-LB evidence when it was added (+x on which base),
and a risk note. Rank by (chance it now hurts) x (size of its effect). Also list 3 "turn it up" knobs (e.g. a lam/weight) worth one probe.
