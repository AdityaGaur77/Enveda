# TASK_R5_SWAPBENCH
First read analysis/deepseek/BRIEF_1208.md.
Build an OFFLINE bench for the neural rank-1 swap (last cell of p531s; find C2_* constants and _C2_E160_STATE).
1. Find the 4 neural scorers' code + weights (jnliang/casmi26-scorer-v7-crossphys, -v9-fwdfrag, -v10-fwdfrag,
   -v11-isomercross). Check if they are already under ext/ or work/; else `kaggle datasets download -d <name> -p ext/<name>`
   (say sizes first; skip any > 3 GB). Run them on CPU over work/r1bench/bench_npc.json candidates (and the v69-fair judge
   as secondary). Say how long per molecule.
2. Measure: when all 4 rank a same-formula challenger above the leader, how often is the challenger the truth vs the
   leader? Split by: ICE/GL-covered vs ICE-blind, ion mode, library_max bucket, margin decile.
3. Price arms vs the shipped rule (cap 15, 4/4, lib guard 0.825, ICE-blind only): cap 25/40/all; 3-of-4; also apply on
   ICE-covered lists when ICE and GL ALSO agree (6/6 unanimity unlocks KEEP1). Jitter control required.
Report: analysis/deepseek/r5_swapbench.md with the arm table and one recommended board arm.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
