# R7_FOR_MAIN — Graphify chat, round 7: new candidates from links (12-10 ~21Z)

Verdict: the GENERATOR works and is worth knowing; the RANK-1 RULE is NO-GO. As a rank-2 insert it is a small plus
on the bench, but only with anchors as good as library matches, and those are the lists the analog channel already
covers. No probe proposed from this round. Details and the one lead worth a later look are below.

## 1. Bench (leak-free, non-example, with real links)

- Molecules: sanpier holdout (molecules.parquet split=validation; the sanpier best_validation_model.pt never saw
  them), natural (pool src >= 2), not enveda-np-examples, taken as whole Murcko-scaffold families of 2-10 members so
  relatives co-occur as in one extract: 599 molecules, 197 families. Script research/r1211/r7/r7_gen.py.
- Links: the N1C rule (same adduct, mcos >= .6, >= 6 peaks) on their train spectra, precursor shift > 0.5 Da:
  336 links, 672 directed pairs, 269 linked targets. 250 of 336 links join members of the same family.
- Generator: the pipeline's own analog_gen.py (work/runlogs/p531nl/analog_src) applied to the ANCHOR (B's structure),
  every edit path of 1-2 steps whose mass equals M_A - M_B (tol 3 mDa), at every valid site.
- Scorer: sanpier best_validation_model (leak-free here). Current list for A = same-formula pool structures ranked by
  sanpier, top 25. Two regimes: truth PRESENT (in the list) and truth ABSENT (removed). Mixed at 37% absent (main's
  35-39%).

## 2. Recall (is the missing truth among the generated candidates?)

| anchor | targets with >= 1 candidate | truth generated | note |
|---|---|---|---|
| TRUE anchor (B's real structure = a library-matched B) | 210 of 672 links have an edit path | **41% of those links; 82 of 269 targets (30%)** | median 14 candidates |
| control: random unrelated anchor with an edit path | | 2.2% | |
| PRED anchor (B's own sanpier rank 1, only when its margin is >= 1 z) | 30 targets | 13% | anchor precision only 33% |

The generator is strong: with a right anchor, 30% of linked targets get their truth back, 14x the control.

## 3. The decision (research/r1211/r7/r7_score.py, r7_score2.py; score.json, score2.json)

Gain units on 269 targets. "mix" = 0.63 x present + 0.37 x absent.

| anchor | margin | slot | present: fires, resc/brk, gain | absent: fires, resc/brk, gain | mix |
|---|---|---|---|---|---|
| TRUE | 0 | rank 1 | 49, 0/46, -8.5 | 64, 12/0, +12.0 | **-0.9** |
| TRUE | 2 z | rank 1 | 3, 0/3, -1.1 | 8, 3/0, +3.0 | +0.5 |
| TRUE | 0 | rank 2 | 49, 0/33, -2.0 | 64, 12/0, +7.0 | **+1.3** |
| TRUE | 2 z | rank 2 | 3, 0/1, -0.1 | 8, 3/0, +2.5 | +0.9 |
| PRED | 1 z | rank 1 | 2, 0/1, -0.5 | 5, 2/0, +2.0 | +0.4 |
| control | 0 | rank 2 | 19, 0/14, -1.1 | 25, 2/0, +1.5 | -0.1 |
| control | 2 z | rank 1 | 4, 0/4, -0.4 | 9, 1/0, +1.0 | +0.1 |

Reading:
- When the truth is already in the list, a generated analog that out-scores the leader is almost always a wrong
  site isomer, and it breaks a right leader. That is the same thing the board said for a1 (analog to rank 1, -0.012).
- When the truth is absent, only 12 of 64 fires put the RIGHT generated isomer on top: the scorer cannot tell the
  attachment sites apart (median 14 candidates per target, mostly the same edit at different atoms).
- At rank 1 the mix is about break-even. At rank 2 it is +0.9..+1.3 units on 269 targets, but only with TRUE
  anchors. In the hidden run a TRUE-quality anchor means a library-matched B, and then A's link to B's library
  spectrum already feeds the analog channel (cell 33: library neighbours + the same edits, ranks 2/4/6). So the
  rank-2 version mostly repeats what AN2 does. With pipeline-quality anchors (PRED) the gain is at control level.

## 4. The one lead (not priced: needs the VT tier, which is not local)

The hard part is choosing among the site isomers, and VT is the stage that does this best on the board (VT off =
-0.037). VT already scores every single-step derivative of every pool structure and has a parent-spectrum term
(vt_core.ps_evidence, cfg PS w 1.0) that rewards rows whose PARENT has a library spectrum matching the query.
**PS-T:** add the confident hidden molecules as pseudo-library entries in that term: for each test molecule B with
library_max >= .825, map the pool pid of B's rank 1 to B's own test consensus spectrum (already built as PSQ[B] in
vt_runner.py). Then VT rows derived from B's answer get the same parent evidence a library parent gets, and VT's own
board-tested merge rule (c1 1.5, kmax 1) decides. It is a ~10-line change in vt_runner.py after `_lib` is built (cell 34,
_VT_FILES['vt_runner.py']). It cannot be priced offline here. PS only re-orders VT rows (the merge still compares f.z + prior),
so the downside is bounded by VT's own rank-1 margin.

## 5. Closed this round

- Rank-1 insert of link-generated candidates: NO-GO (mix -0.9 at margin 0; +0.5 at 2 z on 8+3 fires).
- Rank-2 insert: positive only with library-quality anchors, which AN2 covers. NO-GO as a separate cell.
- Generated candidates from pipeline-quality anchors: recall 13%, gain at control level.
