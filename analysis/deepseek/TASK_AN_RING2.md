# AN_RING2 — does CE-FPS fail only because it cuts one bond?
Read analysis/outside/codex_iso4.md, analysis/outside/codex3/cascade_discriminator.py, analysis/deepseek/an_iso75.md.
CE-FPS enumerates intact + one-bond-cut fragments only. A ring opens only when TWO bonds of it break, so ring-system
isomers (22 of the 75 hard misses) and RDA-type cleavages are invisible to it.
1. Copy the module to analysis/deepseek/ring2/ and add two-bond cuts (both bonds in the same ring, or one ring bond + one
   exocyclic), plus +/- 1-2 H rearrangement as now. Cap fragments per candidate; report the cap.
2. Same judge as codex_iso4 (harness analysis/outside/codex4_eval.py): real pipeline top-25 of work/out_v69-fair{0,1,2},
   z(-final_rank) + w*z(score), w frozen on md5 fit half, tie-averaged MRR@25, test-half bootstrap CI, rank-1 W/L.
   Also report separately on the 22 ring-system (T2/B) molecules in analysis/deepseek/work/iso75_final.csv.
3. Runtime per molecule (Kaggle: 4 CPU, about 1 h slack).
4. Write analysis/deepseek/an_ring2.md (<= 500 words). GO only if test-half CI > 0. Line 1 = PENDING while working.
No edits to kaggle/ or HANDOFF.md. No pushes, no submits.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
