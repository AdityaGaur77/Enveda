# Check of antigravity.md idea 1 (rank-2 -> rank-1 swap), 2026-12-05
Rule: swap rank 1 and 2 when gl_2 > gl_1 and v_rank_2 < v_rank_1. Bench: v69-fair (234).
- Reproduced: fired 43, W 36, L 2, +0.0726, CI [+0.049, +0.096]; both md5 halves positive.
- Leak: 202/234 truths are in the MassSpecGym train fold (stock GLACIER trained on it). So the +0.07 is mostly GLACIER memory.
  This also inflates an_gate.md's "+0.147 GL rerank" number.
- MSG-train-free 32: gl fired 9, W 6 L 1 (+0.078); gl_stock fired 5, W 4 L 0. MSG-free all folds 12: W 3 L 0.
- Board warning: the 0.524 notebook GAINED by undoing ICE+GL on weak molecules; this swap pushes the other way.
Verdict: direction holds on a tiny clean set; not solid. Needs a bigger MSG-free bench (HANDOFF: bench_npc 1016 MSG-free NP mols) before a GPU test.

# Codex (2026-12-05): CERS (report) + FOAM (chat). Codex's worktree lacked OUTSIDE_BRIEF.md (untracked), so it worked from p521 state.
- CERS data check (visible test.parquet): distinct CE settings per molecule 1:59, 2:106, 3:124, 4:111 (frames 20/40/60 + stepped).
  Needs a CE-faithful forward model; HANDOFF l.223 says per-CE GLACIER added ~0; antigravity's BPI60/BPI20 isomer test = 48% (chance).
- FOAM: formula-preserving edits scored by ICEBERG (MSG-trained) = same family as closed graft/analog generators + same MSG leak trap. Park unless an_gold shows the "not in pool" bucket dominates.
