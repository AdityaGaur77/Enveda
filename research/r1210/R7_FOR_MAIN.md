# R7 (scoring chat, 2026-12-10 late): links on the weak group. Verdict: NO-GO, reach too small. No big idea found.

Scripts: research/r1210/r7/test_links.py (links on data/test.parquet, a train-derived proxy), gen_recover.py (rebuild test, non-example).

## 1. Link census on data/test.parquet. CORRECTION: this file is a PROXY, not the hidden set

**Correction (main, verified here: 30/30 test spectra are byte-identical to train rows; see also r12_leader.md):**
data/test.parquet is a format example built from train/enveda-180 molecules. The hidden rerun set is different.
So the counts in this section (110 links, 3.6% edit shifts, ~20 linked weak lists) describe train-derived molecules.
They are not a hidden estimate. The NO-GO in section 3 (oracle parent rebuilds 3.9%) does not use this file and still stands.

N1C edge rule (same adduct, modified cosine >= TAU, >= 6 matched peaks, spectra prepared as cell_15). Output: research/r1210/r7/test_edges.parquet.

| | TAU 0.6 | TAU 0.7 |
|---|---|---|
| links | 110 | ~53 |
| pos-only molecules (276) with any link | 78 | 38 |
| neg+pos (97) / neg-only (27) with a link | 33 / 3 | 15 / 0 |
| links whose mass shift = one known edit (O, CH2, H2, sugars, acyls ...) | **4 of 110 (3.6%)** | 0 |
| visible 12 (all lib >= .825) with a link | 2, linked to 4 weak molecules | 0 |

- Library bench comparison: 17.7% of shifted links there match a known edit (372 links). The hidden families differ by odd
  shifts (for example one family with gaps of 4.003, 20.994, 83.991, 87.994 and 108.988 Da). These are not single biosynthetic edits.
- Weak lists with a link to a CONFIDENT molecule (proxy only): the visible 12 give 4 weak links per 12 confident molecules. If about 16% of
  molecules are confident, expect **~20 hidden weak lists at TAU 0.6, and ~0-9 at TAU 0.7**.

## 2. Rule asked for: "candidates one edit away from the confident molecule's answer" -> NO-GO

- A one-edit relation needs the mass shift to equal the edit. Only 7 hidden pos-only molecules have such a link (TAU 0.6, any neighbour).
  With a confident neighbour that is about 1-2 lists. The best case (both right) is about +0.003. Not worth a slot.
- Deeper candidates (ranks 3-10 -> 1) by the edit relation already lost on the bench (Graphify der3.py: 2 fixes / 8 breaks).
- The similarity part (rank 2 near-twin of the neighbour's answer) is already in p531net (NETSWAP, SIM arm). Nothing new is left.

## 3. Rebuilding ABSENT truths from a linked parent -> NO-GO (absent truths cannot be reached this way)

Non-example isobench links (Graphify iso_edges, TAU 0.6, shift > 0.5 Da), ORACLE parent = the neighbour's true structure,
22 one-step add/remove edits (OH, OMe, NMe, H2, hexose, deoxyhexose, pentose, GlcA, acetyl, malonyl, coumaroyl, caffeoyl,
feruloyl, galloyl, SO3, ...), mass-matched to the observed shift +-0.01 Da:
- A product with the right mass exists on 10% of links. The truth is rebuilt on **12 of 744 links (1.6%) = 11 of 282 molecules (3.9%)**.
- When it hits, a median of 4 regio-variants match. A ranker must still pick one.
- On the hidden set, edit-shaped links are 5x rarer than on this bench (3.6% vs 17.7%).
- History agrees: graft generation (+0.04-0.08 offline) scored no gain on the board in November (graft 0.505/0.509 vs 0.509 base).
So link-anchored generation cannot reach the ~35-39% absent truths.

## 4. What this means for a big gain

- Links help only where the hidden families are; there are ~110 links in 400 molecules and few are simple edits.
  NETSWAP already takes the rank-1/2 part. Building on N1C links has little room left.
- Every "rebuild the missing answer" route tested so far (VT tuning, graft, deep PubChem outsiders, analog inserts) lost or tied on the board.
  The board pays only on present truths moved to rank 1.
- I found no idea with a measured path to +0.01 in one step. The realistic path to gold stays the stack of rank-1 swap wins
  (r2d/r2w/r2x/net/sib) that are already built.

No build, no push.
