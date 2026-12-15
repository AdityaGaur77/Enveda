IDEA

Defaults rejected

Raising the 1500 s nominal cap: ICE already needs 1424 s of 1500 s; the binding variable is the clock when cell 40 starts, not the cap. Training another model or growing the pool on the free T4: generic, and lands in the dead pool-growth/list-blending families. "Parallelize the notebook": too broad; the fact that forces a narrow change is that GL's budget is recomputed after ICE has burned wall time.

Idea

Cell 40 launches ICEBERG and GLACIER concurrently on the two T4s and gives both ONE `_fw_budget(1500)` snapshot. Today line 177 picks a single `cuda`, line 181 runs ICE, then line 183 re-reads the clock and line 185 runs GL, so GL inherits ICE's wall clock. Both runners take `device` as a subprocess flag and accept `cuda:1` (`gl_runner.py:804-807`, `fuse.py:76-77`), so pin ICE to `cuda:0`, GL to `cuda:1`, share one preseeded `ice_site`, and join threads before the rerank at line 209.

Evidence (measured)

`data/test.parquet`: 400 molecules, 1213 spectra. From 3 GPU smoke meta logs: ICE 41.6 pred/s x 145.4 jobs/mol = 1399 s + 25 s load = 1424 s; GL 85.9 pred/s = 677 s + 18 s = 695 s. Serial on one GPU = 2119 s; the second T4 is idle, and GL leaves 805 s of its slot unused. Applying the cell-40 `_fw_left`/`_fw_budget` formulas (lines 18-28): if cell 40 starts at 8.1 h GL gets 496 s (71% of need), at 8.2 h 136 s (20%), at 8.3 h it is skipped; a shared snapshot gives GL 1500/1500/1200 s at those same starts. HANDOFF lines 1003, 1156 and 2270 already record that ICEBERG coverage is budget-set and that late cells silently no-op.

Expected board gain

Zero if cell 40 starts before 8.1 h (no cut). If the guard bites, up to +0.0035: the parent forward-fusion step was 0.514 -> 0.521 and lambda is 0.5/0.5, while one rank-1 flip on ~125 scored molecules is +0.004. Weighted over a stated 6.5-8 h run with cell 40 second-to-last, about +0.001. It is insurance, not a new scorer; on average it will not clear the +0.003 jitter bar.

Exact change

`analysis/outside/p524_decoded/cell_40.py:177` (device), `:179-186` (two budget calls and two serial calls) -> one budget call, two threads on `cuda:0`/`cuda:1`, join before `:209`. Frozen twin for the same reason: `frozen/fcell_41.py:105,123`.

Cheap kill test and control

12-molecule commit smoke: hashes of `_ice_out`/`_gl_out` and `submission.csv` must equal the serial arm, wall 2119 -> 1424 s, `torch.cuda.device_count()==2`. Then the offline arm on the lambda grid {0.4,0.5,0.6} with >=100 random score-jitter draws, fit-selected; report both and require the arm to beat the jitter null.
