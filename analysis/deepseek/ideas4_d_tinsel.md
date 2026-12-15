IDEA
Lens D (ledger neighbour): in p524's weak group, undo overlay+ICEGL but keep the AN2 analog insert.

Defaults rejected: (1) a knob tweak beside a past winner — 217 arms in the 78-arm ledger, max +0.006, plateau; (2) the popularity neighbour of the +0.020 promotion jump — board-falsified at -0.064 (p524pop); (3) copying the newest public notebook — all copies are already stacked; the chain holds no unused add-on.

Five biggest single-change jumps in HANDOFF.md and their neighbours:
+0.035 GLACIER-on-final-list (0.377→0.412): neighbours exhausted (LAM sweep, BASE, ALLCAND, ftA -0.013 ×2 bases, CE-each, Na).
+0.020 V18 promotion (0.412→0.432): neighbour is popularity in any sign — dead family, -0.064 board.
+0.014 midx dedup-fill chain (0.465→0.479 on its base, +0.003 on ours): dedup neighbour tested on a511 (0.511 tie) and uniqpost (0.509).
+0.009 ICE_NOGL (0.434→0.443): ICE weight/coverage neighbours on p514 all worse (0.509–0.510 vs 0.514).
+0.008 global fusion (0.412→0.420): global+promotion scored 0.428 < 0.432.
All five neighbours expect ≤0. The next mechanism jump, STRAT (+0.003, 0.521→0.524), is the only one whose neighbour is still untested.

Evidence (measured by diffing kaggle/p524* notebooks): lib_tau 0.90 (p524st) and negative-mode inclusion (p524sn) are already in flight; AN2_TOP_SHARE 1.0 tested (p524s1 = 0.522); p524sp (0.524) is unrelated. Snapshot choice is the sole untested STRAT knob, and p524's markdown admits the causal stage was not checked. The overlay's evidence is documentation counts (cell 38: PubMed/LOTUS/substances) — the popularity family the board punished. AN2 is spectrum-based (analog neighbours, ranker pred, gated direct<0.80, cell 39) and aimed at exactly the weak group. ICEGL weight-up hurt on p514.

Idea: weak molecules restore `submission_pre_overlay.csv`, then the AN2 rank-2 insert is re-applied for them from `analog_cands.json`. Expected gain +0.000…+0.004 over 0.524 (one rank-2→1 molecule is +0.004 on ~125; p524's whole gain is +0.003): positive only if AN2-in-weak is net-positive while overlay+ICEGL are net-negative. Its certain product is attribution.

Exact change: cell 44 (`cell_44.py:9` `STRAT_SNAPSHOT`, restore loop lines 28–37): after the weak restore, re-apply cell 39's chosen inserts (`cell_39.py:32–44`, AN2_SLOT=2, MIN_PRED=-0.5, share 0.5) restricted to picked molecules. Pure-snapshot ladder needs no new code: `submission_pre_icegl2.csv` (undo ICEGL only), `submission_pre_an2.csv` (undo AN2+ICEGL).

Kill test and jitter control: the commit run is a no-op (weak 270/400, changed 0), so the test is board arms — run pre_icegl2 first; if it scores ≤0.520, ICEGL-undo is not the active ingredient and the idea dies. Required control: 100 random rank-2–25 permutations of weak restored lists, fit-selected over the snapshot grid; p524's +0.003 sits inside the known ~+0.003 Jensen jitter gain, so demand ≥+0.004 over p524 before calling any arm real.

Why here: p524's rerun already writes all three snapshots, so decomposition costs one cell and no new stage — a move no other ledger notebook affords.
