# TASK R10_POLICY — end-to-end policy test of deep outsider insertion on real-looking lists (present AND absent truths)
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No Kaggle push/submit. Max 2 python workers.
Read SKILL_RULE.txt (antialgorithm). Report analysis/deepseek/r10_policy.md, first line GO/NO-GO. Jitter control required.
Context: r8_slots.md models insertion with base rates; r7_conf used the R5 composite proxy lists on bench_npc (your earlier work).
The Kaggle cell analysis/deepseek/deep_cell.py inserts the top-3 outsiders (same formula as the leader, not in the list,
sanpier500 -> CP100 -> z(CP)+z(V11) over list+outsiders) at ranks 2/4/6, rank 1 kept.
1. Build proxy 25-lists for clean held-out molecules (bench_npc or R5 queries) where the truth is sometimes IN the list
   (ranks 1..25) and sometimes ABSENT (drop it from the list), matching the hidden mix: rank1 .49, 2-5 .085, 6-25 .033, absent .39.
2. Run the deep stage (or reuse r5/r8/r9 score pickles) and measure dMRR of: ranks 2/4/6; rank 2 only; ranks 3/5;
   gate "insert only if outsider fused z > best list member at 2-25"; KEEP1 joint rerank of 2-25. Bootstrap CI + jitter control.
3. Also measure the wrong-leader-formula case: when the list leader formula != truth formula, the insert is pure loss. Report
   how often our proxy leaders have the wrong formula and the cost.
