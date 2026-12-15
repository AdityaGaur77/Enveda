# TASK R11_SLOTS — more insertion policies for the deep stage (reuse your R10_POLICY machinery)
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit. Max 2 python workers.
Read SKILL_RULE.txt. Report analysis/deepseek/r11_slots.md, first line GO/NO-GO + the single best policy. Null + jitter control.
Use the R10_POLICY proxy (analysis/deepseek/r10_policy/) and, as a second pmf, the HONEST R10_FULL numbers
(r10_full.md: 66 sanpier-held-out, full pools: top1 .242 top3 .424 top25 .606; the scored pickles under work/ from R10_FULL).
Arms: slots (2,4,6) [shipped]; (2,3,4); (2,4,6,8,10); (2,3,4,6,8); (2,5,8,11,14); 4 outsiders at (2,4,6,8);
and "slots 2/4/6 but only when the list's rank-2..6 members are NOT same-formula-as-leader" (protects present isomers).
Report dMRR with CI under both pmfs; say which policy to ship and the expected gain under the honest pmf.
